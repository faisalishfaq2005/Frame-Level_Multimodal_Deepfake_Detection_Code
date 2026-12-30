"""
Digital silence in the audio windows, and how much detection depends on it.
Usage: python audio_silence.py <folder with test-*.tar> <final_test.csv> results/v2_inference_outputs.npz
"""
import sys, io, glob, tarfile, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
A = {}
for u in sorted(glob.glob(sys.argv[1] + "/test-*.tar")):
    with tarfile.open(u) as t:
        for m in t:
            k, f = m.name.split(".", 1)
            if f == "audio.npy": A[k] = np.load(io.BytesIO(t.extractfile(m).read())).astype(np.float32)[:, 0]
d = np.load(sys.argv[3]); keys = d["keys"]; L = d["labels"]; S = len(keys)
X = np.stack([A[k] for k in keys])                       # [S,10,128,64], each window scaled to [-1,1]
vid = np.array([k.rsplit("_", 1)[0][5:] + ".mp4" for k in keys])
seg = np.array([int(k.rsplit("_s", 1)[1]) for k in keys])
meta = pd.read_csv(sys.argv[2]).set_index("file")
mv = meta.loc[vid, "modify_video"].astype(str).eq("True").values; ma = meta.loc[vid, "modify_audio"].astype(str).eq("True").values
T = {"audio-only": ma & ~mv, "visual-only": mv & ~ma, "both": mv & ma}
pad = X[..., -1].max(-1)                                  # scaled value of the padding (log-mel 0)
colrange = np.ptp(X, axis=2)                              # [S,10,64]
npad = (colrange < 1e-6).sum(-1)
content = 64 - npad                                     # real (non-padding) time columns
floor = ((X < -0.99).mean(2) * (colrange >= 1e-6)).sum(-1) / np.maximum(content, 1)
# digital silence: every REAL column is itself constant at -1 while the padding sits at +1
silent_cols = ((X.max(2) < -0.9)).sum(-1); real_cols = (np.abs(X.mean(2) - pad[..., None]) > 1e-3).sum(-1)
floor = np.maximum(floor, silent_cols / np.maximum(real_cols, 1))
flat = (np.ptp(X.reshape(S, 10, -1), axis=-1) < 1e-3)
print("[1] Per-frame statistics, genuine vs fake")
for t, q in T.items():
    for y in (0, 1):
        s = L[q] == y
        print(f"  {t:12s}{'fake' if y else 'genuine':8s} n={s.sum():4d} wholly constant={100*flat[q][s].mean():.1f}%  "
              f"constant columns median={np.median(npad[q][s]):.0f}  silent (>=20% of audio at floor)={100*(floor[q][s]>.2).mean():.1f}%  "
              f"pad level: median {np.median(pad[q][s]):+.2f}, >0.9 in {100*(pad[q][s]>.9).mean():.1f}%")
sil = (floor > .2)
print("\n[2] Rule 'fake if >=20% of the real audio is digital silence' (no training)")
for t, q in T.items():
    y = L[q].ravel(); p = sil[q].ravel()
    print(f"  {t:12s} precision={y[p].mean() if p.any() else float('nan'):.3f} recall={p[y==1].mean():.3f} FPR={p[y==0].mean():.4f} | videos with such a frame {len(set(vid[q][sil[q].any(1)]))}/{len(set(vid[q]))}")
print("\n[3] Model detection of fake frames, with and without the floor cue")
for m in ["main", "onetoone"]:
    z = d[m + "_logits"]
    for t, q in T.items():
        f = L[q] == 1; anyseg = np.repeat(sil[q].any(1)[:, None], 10, 1)
        a = (z[q][f & anyseg] > 0); b = (z[q][f & ~anyseg] > 0)
        r = L[q] == 0; c = z[q][r & anyseg] > 0; e = z[q][r & ~anyseg] > 0
        cl = ~anyseg
        print(f"  {m:9s}{t:12s} recall: cue in segment {a.mean() if a.size else float('nan'):.3f} (n={a.size}), no cue {b.mean() if b.size else float('nan'):.3f} (n={b.size}); "
              f"AP on cue-free segments {average_precision_score(L[q][cl], z[q][cl]):.3f}")
H = lambda M: -(M.astype(float)*np.log(M.astype(float)+1e-10)).sum(-1).mean(1)
h = H(d["main_v2a"]); fk = L.sum(1) > 0; cue = sil.any(1)
print("\n[4] V->A entropy by cue"); 
for n, s in {"genuine, no cue": ~fk&~cue, "genuine, cue": ~fk&cue, "fake, no cue": fk&~cue, "fake, cue": fk&cue}.items(): print(f"  {n:16s} n={s.sum():3d} H={h[s].mean() if s.any() else float('nan'):.3f}")
print(f"  entropy AUC on cue-free segments: {roc_auc_score(fk[~cue], -h[~cue]):.3f}")
att = d["main_v2a"].astype(float).mean(1)
print("  attention on cue frames %.3f, on other frames of the same segments %.3f" % (att[cue][sil[cue]].mean(), att[cue][~sil[cue]].mean()))
np.savez_compressed(sys.argv[3].replace("v2_inference_outputs", "audio_cue_stats"), keys=keys, floor=floor, pad=pad, npad=npad)
