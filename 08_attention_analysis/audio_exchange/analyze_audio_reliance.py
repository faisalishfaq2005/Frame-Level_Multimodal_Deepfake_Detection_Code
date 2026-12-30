"""
Do predictions and attention follow the AUDIO, even when only the face is fake?
Local, CPU, seconds. Uses v2_inference_outputs.npz.
Usage: python analyze_audio_reliance.py results/v2_inference_outputs.npz <final_test.csv>
"""
import sys, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score
d = np.load(sys.argv[1]); meta = pd.read_csv(sys.argv[2]).set_index("file")
L = d["labels"]; fake = L.sum(1) > 0
vid = np.array([k.rsplit("_", 1)[0].replace("test_", "") + ".mp4" for k in d["keys"]])
mv = meta.loc[vid, "modify_video"].astype(str).eq("True").values
ma = meta.loc[vid, "modify_audio"].astype(str).eq("True").values
T = {"audio-only": ma & ~mv, "visual-only": mv & ~ma, "both": mv & ma}
src = d["opposite_audio_src"]
Ls = L[src]                       # labels of the segment the audio came from
print("[1] Frame detection by manipulation type (normal input)")
for m in ["main", "notransformer", "onetoone"]:
    for t, q in T.items():
        z = d[f"{m}_logits"][q].ravel(); y = L[q].ravel()
        print(f"  {m:14s}{t:12s} AUC={roc_auc_score(y,z):.3f} AP={average_precision_score(y,z):.3f} "
              f"recall={(z[y==1]>0).mean():.3f} FPR={(z[y==0]>0).mean():.3f} base rate={y.mean():.3f}")
print("\n[2] Same-video real<->fake audio exchange: whose labels do the predictions follow?")
for m in ["main", "onetoone"]:
    z0, z1 = d[f"{m}_logits"], d[("" if m == "main" else m + "_") + "opposite_audio_logits"]
    for t, q in T.items():
        r, f = q & ~fake, q & fake
        print(f"  {m:9s}{t:12s} REAL faces + fake-segment audio: flagged at audio-source fake positions "
              f"{100*(z0[r][Ls[r]==1]>0).mean():.1f}% -> {100*(z1[r][Ls[r]==1]>0).mean():.1f}%, other positions "
              f"{100*(z1[r][Ls[r]==0]>0).mean():.1f}%, AUC vs source labels {roc_auc_score(Ls[r].ravel(), z1[r].ravel()):.3f}")
        print(f"  {'':21s} FAKE segs + real-segment audio: recall {100*(z0[f][L[f]==1]>0).mean():.1f}% -> "
              f"{100*(z1[f][L[f]==1]>0).mean():.1f}%, AUC vs own labels {roc_auc_score(L[f].ravel(), z0[f].ravel()):.3f} -> "
              f"{roc_auc_score(L[f].ravel(), z1[f].ravel()):.3f}")
print("\n[3] V->A attention on fake vs genuine audio positions, fake segments (chance = 0.10)")
col = d["main_v2a"].astype(float).mean(1)       # attention received by each audio frame
hc = d["main_v2a_heads"].astype(float).mean(2)
for t, q in T.items():
    q = q & fake & (L.sum(1) < 10)
    print(f"  {t:12s} on fake {col[q][L[q]==1].mean():.3f}  on genuine {col[q][L[q]==0].mean():.3f}  "
          f"AUC(position is fake) {roc_auc_score(L[q].ravel(), col[q].ravel()):.3f}  per head fake-position mass "
          + " ".join(f"{hc[q][:, h][L[q]==1].mean():.3f}" for h in range(4)))
print("\n[4] Entropy variance explained: own-face segment vs audio-source segment")
E = lambda k: -(d[k].astype(float) * np.log(d[k].astype(float) + 1e-10)).sum(-1).mean(1)
H = E("main_v2a")
for c in ["shift_same_video", "swap_other_video", "opposite_audio"]:
    s = d[c + "_src"]; h = E(c + "_v2a")
    print(f"  {c:17s} corr with audio source's original entropy {stats.pearsonr(h, H[s])[0]:.3f}, "
          f"with own (face) segment's {stats.pearsonr(h, H)[0]:.3f}")
