"""
Local analysis of modal_epoch_checks.py: are the findings stable across training epochs?
Usage: python analyze_epochs.py results/v2_epoch_checks.npz <final_test.csv> [results/v2_epoch_checks_respe.npz]
Writes epoch_checks.txt/.json, or epoch_checks_with_respe.txt/.json when the third model is given.
Models: full = original cross-attention, one = one-to-one, respe = cross-attention + residual + position.

Epochs of one run are NOT independent training runs. This shows stability, not seed variance.
All intervals: 95%, resampling whole videos.
"""
import sys, os, ast, json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score

NPZ, CSV = sys.argv[1], sys.argv[2]
OUT_DIR = os.path.dirname(os.path.abspath(NPZ))
FPS, N_FRAMES = 25.0, 60
LINES, RES = [], {}


def out(s=""):
    print(s); LINES.append(str(s))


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


d = dict(np.load(NPZ))
MODELS, NAME = ["full", "one"], "epoch_checks"
if len(sys.argv) > 3:
    extra = dict(np.load(sys.argv[3]))
    for k in ("keys", "labels", "same_src", "other_src"):
        if not np.array_equal(extra[k], d[k]):
            sys.exit(f"The two result files do not describe the same test ({k} differs)")
    d.update({k: v for k, v in extra.items() if k.startswith("respe_")})
    MODELS, NAME = ["full", "respe", "one"], "epoch_checks_with_respe"
ATT = [m for m in MODELS if m != "one"]
keys, L = d["keys"], d["labels"]
S = len(keys)
vid = np.array([k.rsplit("_", 1)[0].replace("test_", "") + ".mp4" for k in keys])
seg = np.array([int(k.rsplit("_s", 1)[1]) for k in keys])
fake = L.sum(1) > 0
meta = pd.read_csv(CSV).set_index("file")
flag = lambda c: meta.loc[vid, c].astype(str).eq("True").values
mv, ma = flag("modify_video"), flag("modify_audio")
TYPES = {"audio-only": ma & ~mv, "face-only": mv & ~ma, "both": mv & ma}
same, other = d["same_src"], d["other_src"]
own = same == np.arange(S)[:, None]
uv, vi = np.unique(vid, return_inverse=True)
gt = {v: [tuple(x) for x in ast.literal_eval(meta.loc[v, "fake_periods"])] for v in uv}
order = {v: np.where(vid == v)[0][np.argsort(seg[vid == v])] for v in uv}
members = [np.where(vi == i)[0] for i in range(len(uv))]
W = np.random.default_rng(0).multinomial(len(uv), np.ones(len(uv)) / len(uv), size=2000)   # video weights
TAGS = ["best"] + [f"e{e}" for e in range(1, 50) if all(f"{m}_e{e}_same_logits" in d for m in MODELS)]


def boot_mean(x, seg_idx):
    """Mean of per-segment values with a video-bootstrap interval."""
    s = np.bincount(vi[seg_idx], x, len(uv)); n = np.bincount(vi[seg_idx], minlength=len(uv))
    den = W @ n
    b = (W @ s)[den > 0] / den[den > 0]
    return float(np.mean(x)), *map(float, np.percentile(b, [2.5, 97.5]))


def pair_mean(M, pairs, rows):
    """Average M over the allowed audio partners of each row; rows without partners are dropped."""
    p = pairs[rows]; keep = p.any(1)
    return (M[rows] * p).sum(1)[keep] / p.sum(1)[keep], rows[keep]


f3 = lambda r: f"{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]"
out(f"{S} segments, {len(uv)} videos, checkpoints: {', '.join(TAGS)}")

# ── 1. Detection ───────────────────────────────────────────────────────────
out("\n[1] Detection at every epoch")
RES["detection"] = {}
rng = np.random.default_rng(0)
draws = [np.concatenate([members[i] for i in rng.integers(len(uv), size=len(uv))]) for _ in range(300)]
for t in TAGS:
    z = {m: d[f"{m}_{t}_same_logits"][np.arange(S), seg] for m in MODELS}
    r = {}
    for m, x in z.items():
        y, p = L.ravel(), x.ravel()
        P = {v: 1 / (1 + np.exp(-x[order[v]].ravel())) for v in uv}
        props = {v: proposals_from_scores(P[v], v) for v in uv}
        r[m] = dict(P=precision_score(y, p > 0, zero_division=0), R=recall_score(y, p > 0), F1=f1_score(y, p > 0),
                    AP=average_precision_score(y, p), AUC=roc_auc_score(y, p),
                    loc50=localization_ap(props, gt, 0.5), loc75=localization_ap(props, gt, 0.75))
        out(f"  {t:5s}{m:5s} " + "  ".join(f"{k}={v:.3f}" for k, v in r[m].items()))
    for x, y in [("one", "full")] + ([("respe", "full"), ("one", "respe")] if "respe" in MODELS else []):
        diff = [average_precision_score(L[i].ravel(), z[x][i].ravel())
                - average_precision_score(L[i].ravel(), z[y][i].ravel()) for i in draws]
        r[f"{x}-{y}"] = dict(dAP=(r[x]["AP"] - r[y]["AP"], *map(float, np.percentile(diff, [2.5, 97.5]))),
                             dF1=r[x]["F1"] - r[y]["F1"])
        out(f"  {t:5s}{x} minus {y}: AP {f3(r[f'{x}-{y}']['dAP'])}   F1 {r[f'{x}-{y}']['dF1']:+.3f}")
    RES["detection"][t] = r

# ── 2. Attention: mismatch vs edited-moment audio ──────────────────────────
out("\n[2] Change in V->A entropy when the audio is replaced")
out("    wrong moment / other video = genuine but mismatched audio; edited audio = from a fake segment, same video")
g, fk = np.where(~fake)[0], np.where(fake)[0]
gen_same, fake_same, gen_other = ~fake[same] & ~own, fake[same] & ~own, ~fake[other]
RES["entropy"] = {m: {} for m in ATT}
for m in ATT:
    for t in TAGS:
        H, Ho = d[f"{m}_{t}_same_Hv2a"], d[f"{m}_{t}_other_Hv2a"]
        H0 = H[np.arange(S), seg]
        r = {"gap": float(H0[~fake].mean() - H0[fake].mean()), "auc": float(roc_auc_score(fake, -H0))}
        def change(M, pairs, rows, base=H0):
            x, k = pair_mean(M, pairs, rows)
            return boot_mean(x - base[k], k)
        r["wrong moment"] = change(H, gen_same, g)
        r["other video"] = change(Ho, gen_other, g)
        for n, q in TYPES.items():
            if q[g].any() and q[fk].any():
                r[f"edited audio, {n}"] = change(H, fake_same, g[q[g]])
                r[f"genuine audio on fake seg, {n}"] = change(H, gen_same, fk[q[fk]])
        if f"{m}_{t}_same_Dv2a" in d:
            D0 = d[f"{m}_{t}_same_Dv2a"][np.arange(S), seg]
            r["diagonal, genuine"] = boot_mean(D0[g], g)
            r["diagonal, fake"] = boot_mean(D0[fk], fk)
            r["diagonal change, wrong moment"] = change(d[f"{m}_{t}_same_Dv2a"], gen_same, g, D0)
            r["diagonal change, other video"] = change(d[f"{m}_{t}_other_Dv2a"], gen_other, g, D0)
        RES["entropy"][m][t] = r
        out(f"  {m:6s}{t:5s}genuine-fake gap {r['gap']:.3f}, AUC {r['auc']:.3f}")
        for k, v in r.items():
            if isinstance(v, tuple):
                out(f"         {k:40s} {f3(v)}")

# ── 2b. Do PREDICTIONS react to mismatched genuine audio? ──────────────────
out("\n[2b] Genuine segments: frames flagged fake (%) with own audio, and change with mismatched genuine audio")
RES["mismatch_predictions"] = {}
for m in MODELS:
    for t in TAGS:
        Z, Zo = (d[f"{m}_{t}_{k}_logits"] > 0 for k in ("same", "other"))
        base = Z[np.arange(S), seg].mean(1) * 100
        r = {"own audio": boot_mean(base[g], g)}
        for k, M, pr in (("wrong moment", Z, gen_same), ("other video", Zo, gen_other)):
            x, idx = pair_mean(M.mean(2) * 100, pr, g)
            r[k] = boot_mean(x - base[idx], idx)
        RES["mismatch_predictions"][f"{m}_{t}"] = r
        out(f"  {m:6s}{t:5s}own {r['own audio'][0]:.1f}%   " + "   ".join(
            f"{k} {r[k][0]:+.1f} [{r[k][1]:+.1f}, {r[k][2]:+.1f}]" for k in ("wrong moment", "other video")))

# ── 3. Contribution of face and audio, all partners in the same video ──────
out("\n[3] Fake frames flagged (%), matched exchange over ALL genuine segments of the same video")
RES["contribution"] = {}
for m in MODELS:
    for t in TAGS:
        Z = d[f"{m}_{t}_same_logits"] > 0
        for n, q in TYPES.items():
            rows, idx = [], []
            for j in fk[q[fk]]:
                G = [i for i in members[vi[j]] if not fake[i]]
                if not G:
                    continue
                p = L[j] == 1
                rows.append((Z[j, seg[j]][p].mean(), np.mean([Z[i, seg[j]][p].mean() for i in G]),
                             np.mean([Z[j, seg[i]][p].mean() for i in G]),
                             np.mean([Z[i, seg[i]][p].mean() for i in G])))
                idx.append(j)
            if not rows:
                continue
            x, idx = np.array(rows) * 100, np.array(idx)
            c = {k: boot_mean(x[:, i], idx) for i, k in enumerate(("original", "audio kept", "face kept", "neither"))}
            c["audio minus face"] = boot_mean(x[:, 1] - x[:, 2], idx)
            c["n"] = len(idx)
            RES["contribution"][f"{m}_{t}_{n}"] = c
            out(f"  {m:5s}{t:5s}{n:11s}n={len(idx):3d}  " + "  ".join(
                f"{k} {c[k][0]:.1f} [{c[k][1]:.0f},{c[k][2]:.0f}]" for k in ("original", "audio kept", "face kept", "neither"))
                + f"  audio-face {c['audio minus face'][0]:+.1f} [{c['audio minus face'][1]:+.0f},{c['audio minus face'][2]:+.0f}]")

# ── 4. Summary over epochs ─────────────────────────────────────────────────
E = [t for t in TAGS if t != "best"]
if E:
    out(f"\n[4] How many of the {len(E)} epochs agree?")
    D, C = RES["detection"], RES["contribution"]
    cnt = lambda f: f"{sum(bool(f(t)) for t in E)}/{len(E)}"
    for pair in [k for k in D[E[0]] if "-" in k]:
        x, y = pair.split("-")
        out(f"  {x} has higher AP than {y}: {cnt(lambda t: D[t][pair]['dAP'][0] > 0)}   interval above 0: "
            f"{cnt(lambda t: D[t][pair]['dAP'][1] > 0)}   interval below 0: {cnt(lambda t: D[t][pair]['dAP'][2] < 0)}   "
            f"higher F1: {cnt(lambda t: D[t][pair]['dF1'] > 0)}")
    k = "edited audio, face-only"
    for m in ATT:
        H = RES["entropy"][m]
        out(f"  {m}: entropy lower on fakes (AUC > 0.6): {cnt(lambda t: H[t]['auc'] > 0.6)}")
        if all(k in H[t] for t in E):
            out(f"  {m}: face-only, edited-moment audio lowers entropy (CI<0): {cnt(lambda t: H[t][k][2] < 0)}   "
                f"by more than both mismatch conditions: {cnt(lambda t: H[t][k][2] < min(H[t]['wrong moment'][1], H[t]['other video'][1]))}")
    for m in MODELS:
        if all(f"{m}_{t}_face-only" in C for t in E):
            out(f"  {m}: face-only, audio contributes more than face: "
                f"{cnt(lambda t: C[f'{m}_{t}_face-only']['audio minus face'][0] > 0)}   interval above 0: "
                f"{cnt(lambda t: C[f'{m}_{t}_face-only']['audio minus face'][1] > 0)}")

with open(os.path.join(OUT_DIR, NAME + ".txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LINES) + "\n")
with open(os.path.join(OUT_DIR, NAME + ".json"), "w") as f:
    json.dump(RES, f, indent=2, default=float)
print(f"\nSaved {OUT_DIR}/{NAME}.txt and {NAME}.json")
