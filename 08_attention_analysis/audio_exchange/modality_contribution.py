"""
How much does each modality contribute? Same fake segments, matched comparison.
For each genuine segment that received the audio of a fake segment, compare three inputs at the
fake positions: fake face + its audio, genuine face + that audio, fake face + genuine audio.
Usage: python modality_contribution.py results/v2_inference_outputs.npz <final_test.csv>
"""
import sys, numpy as np, pandas as pd
d = np.load(sys.argv[1]); meta = pd.read_csv(sys.argv[2]).set_index("file"); L = d["labels"]; fk = L.sum(1) > 0
vid = np.array([k.rsplit("_", 1)[0][5:] + ".mp4" for k in d["keys"]]); src = d["opposite_audio_src"]
f = lambda c: meta.loc[vid, c].astype(str).eq("True").values
mv, ma = f("modify_video"), f("modify_audio")
T = {"audio-only": ma & ~mv, "visual-only": mv & ~ma, "both": mv & ma}
rng = np.random.default_rng(0)
print("[1] Fake frames flagged (%), mean over fake segments [95% CI, video bootstrap]")
for m in ["main", "onetoone"]:
    z0 = d[m + "_logits"] > 0; z1 = d[("" if m == "main" else m + "_") + "opposite_audio_logits"] > 0
    for t, q in T.items():
        rows = []
        for j in np.where(q & fk)[0]:
            users = np.where((src == j) & ~fk)[0]
            if len(users):
                p = L[j] == 1
                rows.append((vid[j], z0[j][p].mean(), z1[users][:, p].mean(), z1[j][p].mean()))
        r = pd.DataFrame(rows, columns=["v", "both", "aud", "face"]); g = [x[["both", "aud", "face"]].values for _, x in r.groupby("v")]
        b = np.array([np.concatenate([g[i] for i in rng.integers(len(g), size=len(g))]).mean(0) for _ in range(2000)])
        c = np.percentile(b, [2.5, 97.5], axis=0) * 100; M = r[["both", "aud", "face"]].mean() * 100
        e = np.percentile(b[:, 1] - b[:, 2], [2.5, 97.5]) * 100
        print(f"  {m:9s}{t:12s} n={len(r):3d}  original {M.iloc[0]:.1f} [{c[0,0]:.0f},{c[1,0]:.0f}] | its audio + genuine face {M.iloc[1]:.1f} [{c[0,1]:.0f},{c[1,1]:.0f}] | "
              f"its face + genuine audio {M.iloc[2]:.1f} [{c[0,2]:.0f},{c[1,2]:.0f}] | audio minus face CI [{e[0]:+.0f},{e[1]:+.0f}]")
H = lambda k: -(d[k].astype(float) * np.log(d[k].astype(float) + 1e-10)).sum(-1).mean(1)
print("\n[2] Entropy after the exchange, by direction")
for w in ["v2a", "a2v"]:
    h0, h1 = H("main_" + w), H("opposite_audio_" + w)
    for t, q in T.items():
        print(f"  {w} {t:12s} genuine {h0[q&~fk].mean():.3f} -> {h1[q&~fk].mean():.3f}   fake {h0[q&fk].mean():.3f} -> {h1[q&fk].mean():.3f}")
