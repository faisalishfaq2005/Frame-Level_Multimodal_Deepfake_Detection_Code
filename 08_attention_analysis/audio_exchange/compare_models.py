"""
Paired video-bootstrap intervals for F1, AP and localization AP between the three models (best checkpoints).
Usage: python compare_models.py results/v2_epoch_checks.npz results/v2_epoch_checks_respe.npz <final_test.csv>
"""
import sys, ast, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, f1_score
src = open(__file__.replace("compare_models", "analyze_epochs"), encoding="utf-8").read()
FPS, N_FRAMES = 25.0, 60
exec(src[src.index("def video_times("):src.index("d = dict(np.load(NPZ))")])      # same localization code as the main analysis
d = {**np.load(sys.argv[1]), **{k: v for k, v in np.load(sys.argv[2]).items() if k.startswith("respe_")}}
meta = pd.read_csv(sys.argv[3]).set_index("file")
vid = np.array([k.rsplit("_", 1)[0][5:] + ".mp4" for k in d["keys"]]); seg = np.array([int(k[-1]) for k in d["keys"]])
uv = np.unique(vid); order = [np.where(vid == v)[0][np.argsort(seg[vid == v])] for v in uv]
Y = np.stack([d["labels"][o].ravel() for o in order])
GT = [[tuple(x) for x in ast.literal_eval(meta.loc[v, "fake_periods"])] for v in uv]
Z, PR = {}, {}
for m in ("full", "respe", "one"):
    z = d[f"{m}_best_same_logits"][np.arange(len(vid)), seg]; Z[m] = np.stack([z[o].ravel() for o in order])
    PR[m] = [proposals_from_scores(1 / (1 + np.exp(-Z[m][i])), v) for i, v in enumerate(uv)]
def scores(m, i):
    P, G = {k: PR[m][j] for k, j in enumerate(i)}, {k: GT[j] for k, j in enumerate(i)}
    return np.array([f1_score(Y[i].ravel(), Z[m][i].ravel() > 0), average_precision_score(Y[i].ravel(), Z[m][i].ravel()),
                     localization_ap(P, G, 0.5), localization_ap(P, G, 0.75)])
rng = np.random.default_rng(0); full = np.arange(len(uv)); draws = [rng.integers(len(uv), size=len(uv)) for _ in range(500)]
pt = {m: scores(m, full) for m in Z}; bs = {m: np.array([scores(m, i) for i in draws]) for m in Z}
N = ["F1", "AP", "locAP@0.5", "locAP@0.75"]
for m in Z: print(f"{m:6s}" + "  ".join(f"{n}={a:.3f} [{l:.3f}, {h:.3f}]" for n, a, l, h in zip(N, pt[m], *np.percentile(bs[m], [2.5, 97.5], axis=0))))
for a, b in (("one", "full"), ("respe", "full"), ("respe", "one")):
    l, h = np.percentile(bs[a] - bs[b], [2.5, 97.5], axis=0)
    print(f"{a} minus {b}: " + "  ".join(f"{n} {x:+.3f} [{p:+.3f}, {q:+.3f}]" for n, x, p, q in zip(N, pt[a] - pt[b], l, h)))
