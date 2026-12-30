"""
Is the V->A attention map of CA set by the audio or by the face?  (genuine segments only)
A map with exchanged audio (face i, audio j) is compared with
  - the map of segment j : same audio, different face
  - the map of segment i : same face, different audio
  - the map of an unrelated genuine segment : both different (baseline)
Distance = total variation between attention rows (0 = identical, 1 = disjoint), with video-bootstrap 95% intervals.
Usage: python face_dependence.py        (reads results/v2_inference_outputs.npz, writes results/face_dependence.txt)
"""
import os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
d = np.load(f"{R}/v2_inference_outputs.npz")
vid = np.array([k.rsplit("_", 1)[0] for k in d["keys"]]); fake = d["labels"].sum(1) > 0
M = d["main_v2a"].astype(float); rng = np.random.default_rng(0)
tv = lambda A, B: 0.5 * np.abs(A - B).sum(-1).mean(-1)
corr = lambda A, B: np.array([np.corrcoef(a.mean(0), b.mean(0))[0, 1] for a, b in zip(A, B)])
uv, vi = np.unique(vid, return_inverse=True); W = rng.multinomial(len(uv), np.ones(len(uv)) / len(uv), size=2000)
L = []
for name in ("shift_same_video", "swap_other_video"):
    X, src = d[f"{name}_v2a"].astype(float), d[f"{name}_src"]
    i = np.where(~fake & ~fake[src] & (src != np.arange(len(src))))[0]; j = src[i]
    u = np.array([rng.choice(np.where(~fake & (vid != vid[a]) & (vid != vid[b]))[0]) for a, b in zip(i, j)])
    L.append(f"{name}: n={len(i)} genuine segments with genuine audio of another segment")
    n = np.bincount(vi[i], minlength=len(uv)); den = W @ n
    def ci(x):
        b = (W @ np.bincount(vi[i], x, len(uv)))[den > 0] / den[den > 0]
        return f"{x.mean():.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"
    for t, ref in (("same audio, different face", j), ("same face, different audio", i), ("unrelated segment", u)):
        L.append(f"  {t:28s} distance {ci(tv(X[i], M[ref]))}   correlation of audio-frame weights {ci(corr(X[i], M[ref]))}")
print("\n".join(L)); open(f"{R}/face_dependence.txt", "w").write("\n".join(L) + "\n")
