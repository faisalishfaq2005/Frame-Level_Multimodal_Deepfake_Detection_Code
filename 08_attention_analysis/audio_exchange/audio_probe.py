"""
Can a simple linear probe find fake frames from the AUDIO spectrogram alone,
including in visual-only videos (audio labelled unmodified)? No deep model is involved.
Usage: python audio_probe.py <folder with test-*.tar shards> <final_test.csv>
"""
import sys, io, glob, tarfile, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score
A, L, K = {}, {}, []
for u in sorted(glob.glob(sys.argv[1] + "/test-*.tar")):
    with tarfile.open(u) as t:
        for m in t:
            k, f = m.name.split(".", 1)
            if f == "audio.npy": A[k] = np.load(io.BytesIO(t.extractfile(m).read())).astype(np.float32)[:, 0]; K.append(k)
            elif f == "labels.npy": L[k] = np.load(io.BytesIO(t.extractfile(m).read()))
meta = pd.read_csv(sys.argv[2]).set_index("file")
rows, y, g = [], [], []
for k in K:
    for j in range(10):
        x = A[k][j]
        pad = np.all(x == 0, axis=0)            # columns padded with log-mel 0 are constant after scaling
        const = np.ptp(x, axis=0) < 1e-6
        v = x[:, ~const] if (~const).any() else x
        rows.append(np.r_[v.mean(1), v.std(1), (~const).sum()]); y.append(L[k][j]); g.append(k.rsplit("_", 1)[0][5:] + ".mp4")
X = np.array(rows); y = np.array(y); g = np.array(g)
mv = meta.loc[g, "modify_video"].astype(str).eq("True").values; ma = meta.loc[g, "modify_audio"].astype(str).eq("True").values
T = {"audio-only": ma & ~mv, "visual-only": mv & ~ma, "both": mv & ma}
print(f"frames {len(y)}, fake {y.sum()}")
clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
feats = {"all bands": slice(0, 256), "loudness/dynamics only (3 summary numbers)": None, "high bands 96-127": np.r_[96:128, 224:256], "low bands 0-63": np.r_[0:64, 128:192]}
S3 = np.c_[X[:, :128].mean(1), X[:, 128:256].mean(1), X[:, :128].std(1)]
print("\n[1] Probe trained and tested within type (5-fold, grouped by video): AUC / AP (base rate)")
for n, c in feats.items():
    Z = S3 if c is None else X[:, c]
    r = []
    for t, q in T.items():
        p = cross_val_predict(clf(), Z[q], y[q], groups=g[q], cv=GroupKFold(5), method="predict_proba")[:, 1]
        r.append(f"{t} {roc_auc_score(y[q], p):.3f}/{average_precision_score(y[q], p):.3f} ({y[q].mean():.3f})")
    print(f"  {n:44s}" + "  ".join(r))
print("\n[2] Transfer: train on audio-only + both, test on visual-only")
q = T["visual-only"]
for n, c in feats.items():
    Z = S3 if c is None else X[:, c]
    m = clf().fit(Z[~q], y[~q]); p = m.predict_proba(Z[q])[:, 1]
    print(f"  {n:44s}AUC={roc_auc_score(y[q], p):.3f} AP={average_precision_score(y[q], p):.3f}")
print("\n[3] Mean (min-max scaled) log-mel, fake minus genuine frames, by band group")
for t, q in T.items():
    d = X[q & (y == 1), :128].mean(0) - X[q & (y == 0), :128].mean(0)
    print(f"  {t:12s}" + " ".join(f"{i}-{i+15}:{d[i:i+16].mean():+.3f}" for i in range(0, 128, 16)))
