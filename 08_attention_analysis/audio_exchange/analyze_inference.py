"""
Local analysis of modal_inference_experiments.py: reads v2_inference_outputs.npz
==========================================================

CPU only, takes under a minute. Produces every number for the new tables:

  0. Sanity check    - recomputes frame metrics; must match 07_evaluation/evaluation_results.txt
  1. Detection       - frame-level and segment-level metrics for the full model and the ablation
  2. Localization    - LAV-DF style AP@0.5/0.75/0.95 and AR@k, plus the 60-frame "oracle ceiling"
  3. Fusion          - does V->A entropy add information beyond the model's own score? (5-fold, grouped by video)
  4. Random controls - does an untrained model / untrained cross-attention show the same entropy gap?
  5. Per-head        - which of the 4 heads carries the signal
  6. Audio swaps     - what happens to attention when we BREAK audio-visual consistency on real segments

Usage (from this folder):
  python analyze_inference.py results/v2_inference_outputs.npz \
      ../../01_data_preprocessing_stage1_split_selection/final_test.csv

Writes results/inference_results.txt (same text as printed) and results/inference_results.json.
"""

import sys, os, ast, json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score,
                             recall_score, f1_score, accuracy_score)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

NPZ, CSV = sys.argv[1], sys.argv[2]
OUT_DIR = os.path.dirname(os.path.abspath(NPZ))
FPS = 25.0                      # LAV-DF videos are 25 fps (Stage 2 uses frames_total / fps)
N_FRAMES, SEG = 60, 10
RESULTS, LINES = {}, []


def out(s=""):
    print(s)
    LINES.append(str(s))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def row_entropy(m):
    """m: [..., 10, 10] rows sum to 1 -> entropy of each row [..., 10]."""
    m = m.astype(np.float64)
    return -(m * np.log(m + 1e-10)).sum(-1)


def diag_strength(m):
    return np.diagonal(m.astype(np.float64), axis1=-2, axis2=-1).mean(-1)


def auc_lower_is_fake(y, x):
    return roc_auc_score(y, -np.asarray(x))


def video_bootstrap(fn, groups, n=2000, seed=0):
    """95% CI of fn(idx) by resampling whole videos."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    pos = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n):
        idx = np.concatenate([pos[g] for g in rng.choice(uniq, len(uniq))])
        try:
            vals.append(fn(idx))
        except ValueError:
            pass
    return np.percentile(vals, [2.5, 97.5])


# ── Load ───────────────────────────────────────────────────────────────────
d = np.load(NPZ)
keys = d["keys"]
labels = d["labels"]                                       # [S,10]
S = len(keys)
vid = np.array([k.rsplit("_", 1)[0].replace("test_", "") + ".mp4" for k in keys])
seg = np.array([int(k.rsplit("_s", 1)[1]) for k in keys])
seg_fake = (labels.sum(1) > 0).astype(int)
frame_vid = np.repeat(vid, SEG)

meta = pd.read_csv(CSV).set_index("file")
missing = set(vid) - set(meta.index)
if missing:
    sys.exit(f"{len(missing)} test videos not found in {CSV}, e.g. {sorted(missing)[:3]}")

out(f"Segments: {S}  videos: {len(set(vid))}  frames: {labels.size}  fake frames: {int(labels.sum())}")

# ── 0/1. Detection metrics ─────────────────────────────────────────────────
def frame_metrics(logits, y):
    p = sigmoid(logits).ravel(); y = y.ravel(); pred = (p > 0.5).astype(int)
    return dict(accuracy=accuracy_score(y, pred), precision_fake=precision_score(y, pred),
                recall_fake=recall_score(y, pred), f1_fake=f1_score(y, pred),
                specificity=((pred == 0) & (y == 0)).sum() / (y == 0).sum(),
                f1_macro=f1_score(y, pred, average="macro"),
                roc_auc=roc_auc_score(y, p), ap=average_precision_score(y, p))

out("\n[0/1] Frame-level detection (threshold 0.5)   <- 'main' must match evaluation_results.txt")
for tag in ["main", "notransformer", "onetoone"]:
    if f"{tag}_logits" not in d:
        continue
    m = frame_metrics(d[f"{tag}_logits"], labels)
    segp = sigmoid(d[f"{tag}_logits"]).max(1)
    m["segment_auc"] = roc_auc_score(seg_fake, segp)
    m["segment_ap"] = average_precision_score(seg_fake, segp)
    RESULTS[f"detection_{tag}"] = m
    out(f"  {tag:14s} " + "  ".join(f"{k}={v:.3f}" for k, v in m.items()))
ci = video_bootstrap(lambda i: average_precision_score(labels[i].ravel(), sigmoid(d["main_logits"][i]).ravel()), vid)
out(f"  main frame AP 95% CI (video bootstrap): [{ci[0]:.3f}, {ci[1]:.3f}]")

if "onetoone_logits" in d:
    P0, P1 = sigmoid(d["main_logits"]), sigmoid(d["onetoone_logits"])
    diffs = {}
    for name, f in {"AP": average_precision_score,
                    "F1": lambda y, p: f1_score(y, p > 0.5)}.items():
        g = lambda i: f(labels[i].ravel(), P1[i].ravel()) - f(labels[i].ravel(), P0[i].ravel())
        ci = video_bootstrap(g, vid, n=1000)
        diffs[name] = dict(diff=g(np.arange(S)), ci=list(ci))
        out(f"  without minus with cross-attention, {name}: {diffs[name]['diff']:+.3f}  95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    RESULTS["onetoone_minus_main"] = diffs

# ── 2. Temporal localization (LAV-DF style) ────────────────────────────────
def video_series(logits_or_labels):
    """Re-assemble each video's 60 values in time order -> {video: array[60]}."""
    series = {}
    for v in np.unique(vid):
        idx = np.where(vid == v)[0]
        idx = idx[np.argsort(seg[idx])]
        series[v] = np.concatenate([logits_or_labels[i] for i in idx])
    return series


def video_times(v):
    r = meta.loc[v]
    dur = r["video_frames"] / FPS if "video_frames" in r and not pd.isna(r["video_frames"]) else r["duration"]
    step = dur / N_FRAMES
    return np.arange(N_FRAMES) * step, step, dur


def iou_1d(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def proposals_from_scores(p, v, thresholds=np.arange(0.1, 0.95, 0.1), nms_iou=0.7, top=20):
    """Runs of consecutive frames above each threshold -> intervals (start, end, score); NMS per video."""
    t, step, dur = video_times(v)
    props = []
    for th in thresholds:
        above = np.r_[False, p > th, False]
        starts = np.where(~above[:-1] & above[1:])[0]
        ends = np.where(above[:-1] & ~above[1:])[0] - 1
        for s, e in zip(starts, ends):
            props.append((max(0.0, t[s] - step / 2), min(dur, t[e] + step / 2), float(p[s:e + 1].mean())))
    props.sort(key=lambda x: -x[2])
    kept = []
    for pr in props:
        if all(iou_1d(pr, k) < nms_iou for k in kept):
            kept.append(pr)
        if len(kept) == top:
            break
    return kept


def localization_ap(props_by_vid, gt_by_vid, thr):
    allp = sorted([(v, s, e, sc) for v, ps in props_by_vid.items() for s, e, sc in ps], key=lambda x: -x[3])
    npos = sum(len(g) for g in gt_by_vid.values())
    used = {v: np.zeros(len(g), bool) for v, g in gt_by_vid.items()}
    tp = np.zeros(len(allp)); fp = np.zeros(len(allp))
    for j, (v, s, e, _) in enumerate(allp):
        g = gt_by_vid.get(v, [])
        ious = np.array([iou_1d((s, e), gg) for gg in g]) if g else np.array([])
        if len(ious) and ious.max() >= thr and not used[v][ious.argmax()]:
            tp[j] = 1; used[v][ious.argmax()] = True
        else:
            fp[j] = 1
    tpc, fpc = np.cumsum(tp), np.cumsum(fp)
    rec = tpc / max(npos, 1); prec = tpc / np.maximum(tpc + fpc, 1e-9)
    mrec = np.r_[0, rec, 1]; mpre = np.r_[0, prec, 0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[i + 1] - mrec[i]) * mpre[i + 1]).sum())


def average_recall(props_by_vid, gt_by_vid, k, thrs=np.arange(0.5, 0.96, 0.05)):
    recs = []
    for thr in thrs:
        hit = tot = 0
        for v, g in gt_by_vid.items():
            ps = props_by_vid.get(v, [])[:k]
            for gg in g:
                tot += 1
                hit += any(iou_1d((s, e), gg) >= thr for s, e, _ in ps)
        recs.append(hit / tot)
    return float(np.mean(recs))


gt = {v: [tuple(x) for x in ast.literal_eval(meta.loc[v, "fake_periods"])] for v in np.unique(vid)}
out("\n[2] Temporal localization on the 150 test videos (AP@IoU; AR@k averaged over IoU 0.5:0.95)")
lab_series = video_series(labels.astype(float))
rows = {}
for tag in ["oracle_60_frames", "main", "notransformer", "onetoone"]:
    if tag == "oracle_60_frames":
        series = lab_series                     # perfect frame labels at the 60 sampled timestamps
    elif f"{tag}_logits" in d:
        series = {v: sigmoid(x) for v, x in video_series(d[f"{tag}_logits"]).items()}
    else:
        continue
    props = {v: proposals_from_scores(p, v) for v, p in series.items()}
    r = {f"AP@{t}": localization_ap(props, gt, t) for t in (0.5, 0.75, 0.95)}
    r.update({f"AR@{k}": average_recall(props, gt, k) for k in (1, 5, 10, 20)})
    rows[tag] = r
    out(f"  {tag:17s} " + "  ".join(f"{k}={v:.3f}" for k, v in r.items()))
RESULTS["localization"] = rows
out("  (oracle = best achievable when only 60 frames per video are seen; report it as the ceiling)")

# ── 3. Fusion: does attention entropy add information? ─────────────────────
v2a = d["main_v2a"].astype(np.float64)                     # [S,10,10] head-averaged
a2v = d["main_a2v"].astype(np.float64)
v2a_rowH = row_entropy(v2a)                                # [S,10] one per video frame
seg_H = v2a_rowH.mean(1)                                   # [S]
logit = d["main_logits"]

X_frame = {
    "model score only":            logit.reshape(-1, 1),
    "entropy only":                np.c_[v2a_rowH.ravel(), np.repeat(seg_H, SEG)],
    "model score + entropy":       np.c_[logit.ravel(), v2a_rowH.ravel(), np.repeat(seg_H, SEG)],
}
if "onetoone_logits" in d:            # does the full model's entropy help the stronger model?
    z = d["onetoone_logits"].ravel()
    X_frame["one-to-one score only"] = z.reshape(-1, 1)
    X_frame["one-to-one score + entropy"] = np.c_[z, v2a_rowH.ravel(), np.repeat(seg_H, SEG)]
y_frame = labels.ravel()
out("\n[3] Fusion, frame level (5-fold CV grouped by video, logistic regression)")
fusion = {}
gkf = GroupKFold(n_splits=5)
for name, X in X_frame.items():
    oof = np.zeros(len(y_frame))
    for tr, te in gkf.split(X, y_frame, frame_vid):
        clf = LogisticRegression(max_iter=1000).fit(X[tr], y_frame[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    fusion[name] = oof
    out(f"  {name:24s} AUC={roc_auc_score(y_frame, oof):.3f}  AP={average_precision_score(y_frame, oof):.3f}")
delta = lambda i: (average_precision_score(y_frame[i], fusion["model score + entropy"][i])
                   - average_precision_score(y_frame[i], fusion["model score only"][i]))
frame_idx_by_vid = np.repeat(np.arange(S), SEG)            # bootstrap over videos at frame level
ci = video_bootstrap(lambda i: delta(np.concatenate([np.arange(j * SEG, j * SEG + SEG) for j in i])), vid, n=1000)
out(f"  delta AP (score+entropy minus score) 95% CI (video bootstrap): [{ci[0]:+.3f}, {ci[1]:+.3f}]")
RESULTS["fusion_frame"] = {k: {"auc": roc_auc_score(y_frame, v), "ap": average_precision_score(y_frame, v)}
                           for k, v in fusion.items()}
RESULTS["fusion_frame"]["delta_ap_ci"] = list(ci)

out("\n[3b] Fusion, segment level ('does this segment contain a fake?')")
segX = {"max model score": sigmoid(logit).max(1, keepdims=True),
        "entropy only": seg_H.reshape(-1, 1),
        "max model score + entropy": np.c_[sigmoid(logit).max(1), seg_H]}
for name, X in segX.items():
    oof = np.zeros(S)
    for tr, te in gkf.split(X, seg_fake, vid):
        oof[te] = LogisticRegression(max_iter=1000).fit(X[tr], seg_fake[tr]).predict_proba(X[te])[:, 1]
    out(f"  {name:28s} AUC={roc_auc_score(seg_fake, oof):.3f}  AP={average_precision_score(seg_fake, oof):.3f}")

# ── 4. Random-weight controls ──────────────────────────────────────────────
out("\n[4] Is the entropy gap LEARNED? (V->A entropy, real vs fake segments)")
ctrl = {}
for tag in ["main"] + sorted(k[:-7] for k in d.files if k.startswith("random_") and k.endswith("_logits")):
    H = row_entropy(d[f"{tag}_v2a"]).mean(1)
    ctrl[tag] = dict(real=H[seg_fake == 0].mean(), fake=H[seg_fake == 1].mean(),
                     auc=auc_lower_is_fake(seg_fake, H), d=(H[seg_fake == 0].mean() - H[seg_fake == 1].mean()) / H.std())
    out(f"  {tag:16s} H_real={ctrl[tag]['real']:.3f}  H_fake={ctrl[tag]['fake']:.3f}  "
        f"AUC={ctrl[tag]['auc']:.3f}  (ln10 = 2.303 is perfectly uniform)")
RESULTS["random_controls"] = ctrl

# ── 5. Per-head analysis ───────────────────────────────────────────────────
out("\n[5] Per-head attention (trained model)")
heads = {}
for direction in ["v2a", "a2v"]:
    Hh = row_entropy(d[f"main_{direction}_heads"]).mean(-1)      # [S,4]
    Dh = diag_strength(d[f"main_{direction}_heads"])              # [S,4]
    for h in range(Hh.shape[1]):
        heads[f"{direction}_head{h}"] = dict(
            H_real=Hh[seg_fake == 0, h].mean(), H_fake=Hh[seg_fake == 1, h].mean(),
            entropy_auc=auc_lower_is_fake(seg_fake, Hh[:, h]),
            diag_real=Dh[seg_fake == 0, h].mean(), diag_fake=Dh[seg_fake == 1, h].mean())
        r = heads[f"{direction}_head{h}"]
        out(f"  {direction} head {h}: H real {r['H_real']:.3f} fake {r['H_fake']:.3f} AUC {r['entropy_auc']:.3f} | "
            f"diag real {r['diag_real']:.3f} fake {r['diag_fake']:.3f}")
RESULTS["heads"] = heads

# ── 6. Audio-swap interventions on REAL segments ───────────────────────────
out("\n[6] Breaking audio-visual consistency on REAL segments (paired, same video frames)")
H_main = row_entropy(d["main_v2a"]).mean(1)
D_main = diag_strength(d["main_v2a"])
P_main = (sigmoid(logit) > 0.5).mean(1)
real = seg_fake == 0
out(f"  reference: genuine real segs H={H_main[real].mean():.3f}; genuine FAKE segs H={H_main[~real].mean():.3f}")
swaps = {}
for cond in ["shuffle_within", "shift_same_video", "swap_other_video"]:
    if f"{cond}_logits" not in d:
        continue
    src = d[f"{cond}_src"] if f"{cond}_src" in d else np.arange(S)
    sel = real & (seg_fake[src] == 0) & (src != np.arange(S))   # real target AND real source audio
    if cond == "shuffle_within":
        sel = real.copy()
    Hc = row_entropy(d[f"{cond}_v2a"]).mean(1)
    Dc = diag_strength(d[f"{cond}_v2a"])
    Pc = (sigmoid(d[f"{cond}_logits"]) > 0.5).mean(1)
    w = stats.wilcoxon(Hc[sel], H_main[sel]) if np.any(Hc[sel] != H_main[sel]) else None
    swaps[cond] = dict(n=int(sel.sum()), H_before=H_main[sel].mean(), H_after=Hc[sel].mean(),
                       p=(w.pvalue if w else 1.0), diag_before=D_main[sel].mean(), diag_after=Dc[sel].mean(),
                       frac_frames_flagged_before=P_main[sel].mean(), frac_frames_flagged_after=Pc[sel].mean())
    r = swaps[cond]
    out(f"  {cond:17s} n={r['n']:3d}  H {r['H_before']:.3f} -> {r['H_after']:.3f} (Wilcoxon p={r['p']:.1e})  "
        f"diag {r['diag_before']:.3f} -> {r['diag_after']:.3f}  "
        f"frames flagged fake {100 * r['frac_frames_flagged_before']:.1f}% -> {100 * r['frac_frames_flagged_after']:.1f}%")
    k = f"onetoone_{cond}_logits"
    if k in d:
        b = (d["onetoone_logits"][sel] > 0).mean(); a = (d[k][sel] > 0).mean()
        r.update(onetoone_flagged_before=b, onetoone_flagged_after=a)
        out(f"  {'':17s} one-to-one model: frames flagged fake {100 * b:.1f}% -> {100 * a:.1f}%")
RESULTS["audio_swaps"] = swaps
out("  Note: the cross-attention block has no positional encoding, so shuffling audio INSIDE a segment only")
out("  permutes attention columns: entropy is unchanged by construction. The shift/swap conditions are the real tests.")

# ── 7. Exchange real and fake audio within the same video ──────────────────
if "opposite_audio_v2a" in d:
    out("\n[7] Is the low entropy caused by the fake AUDIO or the fake VIDEO? (same-video real <-> fake audio exchange)")
    Hc = row_entropy(d["opposite_audio_v2a"]).mean(1)
    moved = d["opposite_audio_src"] != np.arange(S)
    mv = meta.loc[vid, "modify_video"].astype(str).eq("True").values
    ma = meta.loc[vid, "modify_audio"].astype(str).eq("True").values
    RESULTS["opposite_audio"] = {}
    for name, t in {"audio-only": ma & ~mv, "visual-only": mv & ~ma, "both": mv & ma}.items():
        for lab, c in {"real segs given FAKE-segment audio": real, "fake segs given REAL-segment audio": ~real}.items():
            q = t & c & moved
            if q.sum() < 5:
                continue
            p = stats.wilcoxon(Hc[q], H_main[q]).pvalue
            RESULTS["opposite_audio"][f"{name} | {lab}"] = dict(
                n=int(q.sum()), H_before=H_main[q].mean(), H_after=Hc[q].mean(), p=p)
            out(f"  {name:11s} {lab}: n={q.sum():3d}  H {H_main[q].mean():.3f} -> {Hc[q].mean():.3f}  (Wilcoxon p={p:.1e})")
    out("  In visual-only videos the 'fake-segment audio' is genuine audio, so those rows act as a negative control.")

# ── Save ───────────────────────────────────────────────────────────────────
with open(os.path.join(OUT_DIR, "inference_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LINES) + "\n")
with open(os.path.join(OUT_DIR, "inference_results.json"), "w") as f:
    json.dump(RESULTS, f, indent=2, default=float)
print(f"\nSaved {OUT_DIR}/inference_results.txt and inference_results.json")
