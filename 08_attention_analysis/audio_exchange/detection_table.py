"""
Table I of the paper: detection and localization of the four models, with paired video-bootstrap intervals.
Usage: python detection_table.py <final_test.csv>      (reads results/v2_*.npz, writes results/detection_table.txt)
"""
import ast, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
FPS, N_FRAMES = 25.0, 60
src = open(f"{HERE}/analyze_epochs.py", encoding="utf-8").read()
exec(src[src.index("def video_times("):src.index("d = dict(np.load(NPZ))")])      # same localization code as the main analysis
NAMES = "P R F1 AP AUC loc50 loc75".split()


def scores(y, z, props, gt):
    p = z > 0; tp, fp, fn = (p & (y == 1)).sum(), (p & (y == 0)).sum(), (~p & (y == 1)).sum()
    P, G = dict(enumerate(props)), dict(enumerate(gt))
    return [tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn), average_precision_score(y, z), roc_auc_score(y, z),
            localization_ap(P, G, 0.5), localization_ap(P, G, 0.75)]


def work(job):
    Y, Z, PR, GT, draws = job
    return np.array([scores(Y[i].ravel(), Z[i].ravel(), [PR[j] for j in i], [GT[j] for j in i]) for i in draws])


if __name__ == "__main__":
    R = f"{HERE}/results/"
    a, b, c = (np.load(R + f) for f in ("v2_epoch_checks.npz", "v2_epoch_checks_respe.npz", "v2_inference_outputs.npz"))
    assert np.array_equal(a["keys"], b["keys"]) and np.array_equal(a["keys"], c["keys"]) and np.array_equal(a["labels"], c["labels"])
    keys = a["keys"]; meta = pd.read_csv(sys.argv[1]).set_index("file")
    vid = np.array([k.rsplit("_", 1)[0][5:] + ".mp4" for k in keys]); seg = np.array([int(k[-1]) for k in keys]); r = np.arange(len(keys))
    raw = {"No temporal": c["notransformer_logits"], "CA": a["full_best_same_logits"][r, seg],
           "CA-Res": b["respe_best_same_logits"][r, seg], "ST": a["one_best_same_logits"][r, seg]}
    uv = np.unique(vid); order = [np.where(vid == v)[0][np.argsort(seg[vid == v])] for v in uv]
    Y = np.stack([a["labels"][o].ravel() for o in order]).astype(int)
    GT = [[tuple(x) for x in ast.literal_eval(meta.loc[v, "fake_periods"])] for v in uv]
    Z = {m: np.stack([z[o].ravel() for o in order]) for m, z in raw.items()}
    PR = {m: [proposals_from_scores(1 / (1 + np.exp(-z[j])), v) for j, v in enumerate(uv)] for m, z in Z.items()}
    rng = np.random.default_rng(1); draws = [rng.integers(len(uv), size=len(uv)) for _ in range(1000)]
    jobs = [(m, d) for m in Z for d in np.array_split(np.array(draws), 2)]
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(work, [(Y, Z[m], PR[m], GT, d) for m, d in jobs]))
    B = {m: np.concatenate([x for (n, _), x in zip(jobs, res) if n == m]) for m in Z}
    pt = {m: work((Y, Z[m], PR[m], GT, [np.arange(len(uv))]))[0] for m in Z}
    L = [f"{len(uv)} videos, {Y.size} frames, {Y.sum()} fake, {sum(map(len, GT))} edited intervals; 1000 video bootstraps",
         f"all-genuine accuracy {1 - Y.mean():.3f}"]
    for m in Z:
        L.append(f"{m:12s} acc={((Z[m] > 0) == Y).mean():.3f}  " + "  ".join(f"{n}={v:.3f}" for n, v in zip(NAMES, pt[m])))
    for x, y in (("CA", "No temporal"), ("ST", "CA"), ("CA-Res", "CA"), ("CA-Res", "ST")):
        lo, hi = np.percentile(B[x] - B[y], [2.5, 97.5], axis=0)
        L.append(f"{x} minus {y}: " + "  ".join(f"{n} {v:+.3f} [{l:+.3f}, {h:+.3f}]" for n, v, l, h in zip(NAMES, pt[x] - pt[y], lo, hi)))
    print("\n".join(L)); open(R + "detection_table.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
