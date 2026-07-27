"""
Local Attention Visualizer — Deepfake Detection (population-level)
=================================================================

Consumes `attention_data.npz` (produced by `modal_attention_extract.py`, run
over the WHOLE test split) and renders population-level evidence:

  1. averaged_heatmaps.png    — mean 10x10 V->A and A->V attention maps for REAL
                                 vs FAKE (4 heatmaps). The single "this is what
                                 real vs fake attention looks like" figure.
  2. distributions.png        — real-vs-fake violin+box for every scalar metric
                                 (entropy, diagonal, off-diagonal), annotated with
                                 Mann-Whitney U p-value and Cohen's d.
  3. roc_separability.png     — ROC curve for each metric used as a lone
                                 real/fake detector (AUC in the legend).
  4. exemplar_XX_*.png        — 2-3 hand-picked segments per class (full detail).
  5. summary_statistics.csv   — means/stds/p-values/AUC/effect-size table.

Setup (local, one time):
  pip install numpy matplotlib seaborn pandas scipy scikit-learn

Run:
  python visualize_attention.py
  python visualize_attention.py --data attention_data.npz --out attention_visualizations
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_curve, auc


# metric key -> (nice name, "higher value favors which class?")
METRICS = [
    ("v2a_ent",  "V→A Entropy"),
    ("a2v_ent",  "A→V Entropy"),
    ("v2a_diag", "V→A Diagonal"),
    ("a2v_diag", "A→V Diagonal"),
    ("v2a_off",  "V→A Off-Diagonal"),
    ("a2v_off",  "A→V Off-Diagonal"),
]


def cohens_d(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    pooled = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return float((np.mean(b) - np.mean(a)) / pooled) if pooled > 0 else float("nan")


# ─────────────────────────── 1. averaged heatmaps ───────────────────────────

def plot_averaged_heatmaps(d, save_path):
    panels = [
        ("mean_v2a_real", "REAL: Video→Audio", "YlOrRd", "Audio Frame", "Video Frame"),
        ("mean_v2a_fake", "FAKE: Video→Audio", "YlOrRd", "Audio Frame", "Video Frame"),
        ("mean_a2v_real", "REAL: Audio→Video", "YlGnBu", "Video Frame", "Audio Frame"),
        ("mean_a2v_fake", "FAKE: Audio→Video", "YlGnBu", "Video Frame", "Audio Frame"),
    ]
    n_real, n_fake = int(d["n_real"]), int(d["n_fake"])
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    for ax, (key, title, cmap, xl, yl) in zip(axes.ravel(), panels):
        mat = d[key]
        vmax = float(mat.max())
        sns.heatmap(mat, annot=True, fmt=".2f", cmap=cmap, square=True,
                    vmin=0, vmax=max(vmax, 0.15), cbar_kws={"label": "Mean Attention"}, ax=ax)
        cnt = n_real if "real" in key else n_fake
        ax.set_title(f"{title}   (n={cnt})", fontsize=13, fontweight="bold")
        ax.set_xlabel(xl); ax.set_ylabel(yl)
    fig.suptitle("Population-Averaged Cross-Modal Attention  (Real vs Fake)",
                 fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path / "averaged_heatmaps.png", dpi=150, bbox_inches="tight")
    plt.close()


# ─────────────────────────── 2. distributions + stats ───────────────────────

def plot_distributions(df, save_path):
    real = df[df["label_type"] == "REAL"]
    fake = df[df["label_type"] == "FAKE"]

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    stats_rows = []
    for ax, (key, name) in zip(axes.ravel(), METRICS):
        r, f = real[key].values, fake[key].values
        # violin + overlaid box
        parts = ax.violinplot([r, f], positions=[0, 1], showextrema=False)
        for pc, c in zip(parts["bodies"], ["green", "red"]):
            pc.set_facecolor(c); pc.set_alpha(0.35)
        bp = ax.boxplot([r, f], positions=[0, 1], widths=0.25, patch_artist=True)
        for patch, c in zip(bp["boxes"], ["green", "red"]):
            patch.set_facecolor(c); patch.set_alpha(0.6)

        try:
            u, p = mannwhitneyu(r, f, alternative="two-sided")
        except ValueError:
            p = float("nan")
        dval = cohens_d(r, f)
        sig = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."
        ax.set_title(f"{name}\np={p:.2e} ({sig})   |d|={abs(dval):.2f}",
                     fontsize=12, fontweight="bold")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Real", "Fake"])
        ax.grid(True, alpha=0.3, axis="y")

        stats_rows.append({
            "Metric": name,
            "Real_Mean": float(np.mean(r)), "Real_Std": float(np.std(r, ddof=1)),
            "Fake_Mean": float(np.mean(f)), "Fake_Std": float(np.std(f, ddof=1)),
            "MannWhitney_p": float(p), "Cohens_d": float(dval),
        })

    fig.suptitle("Attention-Metric Distributions: Real vs Fake  (all test segments)",
                 fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path / "distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    return pd.DataFrame(stats_rows)


# ─────────────────────────── 3. ROC separability ────────────────────────────

def plot_roc(df, save_path, stats_df):
    y = (df["label_type"].values == "FAKE").astype(int)   # fake = positive
    fig, ax = plt.subplots(figsize=(9, 8))
    aucs = {}
    for key, name in METRICS:
        score = df[key].values.astype(float)
        fpr, tpr, _ = roc_curve(y, score)
        a = auc(fpr, tpr)
        if a < 0.5:                       # metric points the other way -> flip
            fpr, tpr, _ = roc_curve(y, -score)
            a = auc(fpr, tpr)
        aucs[name] = a
        ax.plot(fpr, tpr, linewidth=2, label=f"{name}  (AUC={a:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance (0.500)")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("Single-Metric Separability (Fake = positive)", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path / "roc_separability.png", dpi=150, bbox_inches="tight")
    plt.close()
    stats_df["AUC_as_detector"] = stats_df["Metric"].map(aucs)
    return stats_df


# ─────────────────────────── 4. exemplar figures ────────────────────────────

def visualize_exemplar(v2a, a2v, scores, preds, labs, frames, save_file, title_name, label_type):
    N = v2a.shape[0]; x = np.arange(N)
    v2a_ent = -np.sum(v2a * np.log(v2a + 1e-10), axis=1)
    a2v_ent = -np.sum(a2v * np.log(a2v + 1e-10), axis=1)
    accuracy = (preds == labs).mean() * 100.0

    fig = plt.figure(figsize=(20, 18))
    gs = fig.add_gridspec(4, 3, hspace=0.4, wspace=0.3)

    for j in range(N):
        axf = fig.add_subplot(gs[0, :].subgridspec(1, N)[0, j])
        axf.imshow(frames[j]); axf.axis("off")
        axf.set_title(f"f{j}\nGT={int(labs[j])} P={int(preds[j])}", fontsize=8)

    ax1 = fig.add_subplot(gs[1, 0])
    sns.heatmap(v2a, annot=True, fmt=".2f", cmap="YlOrRd", square=True, vmin=0, vmax=1,
                cbar_kws={"label": "Attention"}, ax=ax1)
    ax1.set_title(f"Video→Audio\nDiag: {np.mean(np.diag(v2a)):.3f}", fontweight="bold")
    ax1.set_xlabel("Audio Frame"); ax1.set_ylabel("Video Frame")

    ax2 = fig.add_subplot(gs[1, 1])
    sns.heatmap(a2v, annot=True, fmt=".2f", cmap="YlGnBu", square=True, vmin=0, vmax=1,
                cbar_kws={"label": "Attention"}, ax=ax2)
    ax2.set_title(f"Audio→Video\nDiag: {np.mean(np.diag(a2v)):.3f}", fontweight="bold")
    ax2.set_xlabel("Video Frame"); ax2.set_ylabel("Audio Frame")

    ax3 = fig.add_subplot(gs[1, 2])
    ax3.plot(x, np.diag(v2a), "o-", label="V→A Diagonal")
    ax3.plot(x, np.diag(a2v), "s-", label="A→V Diagonal")
    ax3.axhline(1.0 / N, color="r", ls="--", alpha=0.5, label="Random")
    ax3.set_title("Diagonal Strength"); ax3.set_ylim([0, 1])
    ax3.legend(); ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(gs[2, 0])
    ax4.bar(x, v2a_ent, color="coral", alpha=0.7)
    ax4.axhline(np.log(N), color="r", ls="--", alpha=0.5, label=f"Max ({np.log(N):.2f})")
    ax4.set_title(f"V→A Entropy (mean {v2a_ent.mean():.2f})"); ax4.legend(); ax4.grid(True, alpha=0.3, axis="y")

    ax5 = fig.add_subplot(gs[2, 1])
    ax5.bar(x, a2v_ent, color="skyblue", alpha=0.7)
    ax5.axhline(np.log(N), color="r", ls="--", alpha=0.5, label=f"Max ({np.log(N):.2f})")
    ax5.set_title(f"A→V Entropy (mean {a2v_ent.mean():.2f})"); ax5.legend(); ax5.grid(True, alpha=0.3, axis="y")

    ax6 = fig.add_subplot(gs[2, 2])
    ax6.bar(["V→A", "A→V"],
            [(v2a.sum() - np.trace(v2a)) / N, (a2v.sum() - np.trace(a2v)) / N],
            color=["coral", "skyblue"], alpha=0.7)
    ax6.set_title("Off-Diagonal Mass"); ax6.grid(True, alpha=0.3, axis="y")

    ax7 = fig.add_subplot(gs[3, :])
    ax7.plot(x, labs, "go-", label="Ground Truth", linewidth=3, markersize=10, alpha=0.7)
    ax7.plot(x, preds, "rx-", label="Predictions", linewidth=2, markersize=8, alpha=0.7)
    ax7.plot(x, scores, "b.--", label="Fake Probability", linewidth=1, alpha=0.5)
    ax7.set_ylim([-0.1, 1.1]); ax7.set_xlabel("Frame Index"); ax7.set_ylabel("Label")
    ax7.set_title("Frame-wise Predictions vs Ground Truth", fontweight="bold")
    ax7.legend(); ax7.grid(True, alpha=0.3)

    fig.suptitle(f"{label_type} exemplar — {title_name} | Accuracy: {accuracy:.1f}%",
                 fontsize=16, fontweight="bold", y=0.995)
    plt.savefig(save_file, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="attention_data.npz")
    ap.add_argument("--out", default="attention_visualizations")
    args = ap.parse_args()

    d = np.load(args.data, allow_pickle=True)
    save_path = Path(args.out); save_path.mkdir(parents=True, exist_ok=True)

    n_real, n_fake = int(d["n_real"]), int(d["n_fake"])
    print(f"Loaded metrics for {n_real} real + {n_fake} fake segments.")

    # per-segment scalar dataframe
    df = pd.DataFrame({
        "key": d["m_key"], "label_type": d["m_label_type"],
        "v2a_diag": d["m_v2a_diag"], "a2v_diag": d["m_a2v_diag"],
        "v2a_ent": d["m_v2a_ent"], "a2v_ent": d["m_a2v_ent"],
        "v2a_off": d["m_v2a_off"], "a2v_off": d["m_a2v_off"],
        "acc": d["m_acc"], "n_fake": d["m_nfake"],
    })
    df.to_csv(save_path / "per_segment_metrics.csv", index=False)

    print("Building averaged heatmaps...")
    plot_averaged_heatmaps(d, save_path)

    print("Building distributions + significance tests...")
    stats_df = plot_distributions(df, save_path)

    print("Building ROC separability...")
    stats_df = plot_roc(df, save_path, stats_df)
    stats_df.to_csv(save_path / "summary_statistics.csv", index=False)
    print("\nSummary statistics (real vs fake):")
    print(stats_df.to_string(index=False))

    # exemplars
    if "ex_v2a" in d.files:
        print("\nRendering exemplars...")
        for i in range(d["ex_v2a"].shape[0]):
            lt = str(d["ex_label_type"][i]); name = str(d["ex_key"][i])
            visualize_exemplar(
                d["ex_v2a"][i], d["ex_a2v"][i], d["ex_scores"][i],
                d["ex_preds"][i], d["ex_labels"][i], d["ex_frames"][i],
                save_path / f"exemplar_{i:02d}_{lt}_{name}.png", name, lt,
            )
            print(f"  exemplar {lt}: {name}")
    else:
        print("\n(no exemplars stored in npz)")

    print(f"\nDone. Figures + CSVs in: {save_path.resolve()}")


if __name__ == "__main__":
    main()
