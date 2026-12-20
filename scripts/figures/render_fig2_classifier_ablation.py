"""Fig. 2 -- classifier ablation on the validation split (1,206 crops: 201 FP / 1,005 TP).

Six configurations, all evaluated on the same validation crops and none trained on
AI Weapons images: v1, v2, Model A (seed 0), Model B (seed 42), Model C (seed 123)
and the 3-seed majority-vote ensemble. v3 is not shown (its validation set differs:
299 FP / 1,263 TP); v4 and v5 are not shown (trained with crops cut from AI Weapons
images, which is the cross-domain test set).

Inputs (results/classifier/): rehead_classifier_v1_val_metrics.json,
rehead_classifier_v2_summary.json, ensemble_evaluation.json.
Output: figures/fig2_classifier_ablation.png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as cfg  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = cfg.REPO_ROOT / "results" / "classifier"
OUT = cfg.REPO_ROOT / "figures" / "fig2_classifier_ablation.png"
CM = 1 / 2.54

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600,
})


def load():
    v1 = json.load(open(RES / "rehead_classifier_v1_val_metrics.json"))
    v2 = json.load(open(RES / "rehead_classifier_v2_summary.json"))
    ens = json.load(open(RES / "ensemble_evaluation.json"))
    rows = [("v1", v1["recall_false_positive"], v1["precision_false_positive"], v1["macro_f1"]),
            ("v2", v2["best_val_recall"]["false_positive"], v2["best_val_precision"]["false_positive"],
             v2["best_epoch_macro_f1"])]
    for key, label in [("model_a", "Model A\n(seed 0)"), ("model_b", "Model B\n(seed 42)"),
                       ("model_c", "Model C\n(seed 123)")]:
        m = ens["individual"][key]
        rows.append((label, m["recall"][0], m["precision"][0], m["macro_f1"]))
    m = ens["ensemble"]["majority_vote"]
    rows.append(("Ensemble\n(3 seeds)", m["recall"][0], m["precision"][0], m["macro_f1"]))
    return rows


def main():
    rows = load()
    assert len(rows) == 6
    labels = [r[0] for r in rows]
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(16 * CM, 10 * CM))
    series = [("Recall (false-positive class)", 1, "o", "#b2182b"),
              ("Precision (false-positive class)", 2, "s", "#2166ac"),
              ("Macro F1", 3, "^", "#1b7837")]
    for name, idx, marker, color in series:
        ys = [r[idx] for r in rows]
        ax.plot(x, ys, marker=marker, color=color, linewidth=1.2, markersize=5, label=name)
        for xi, (r, yi) in enumerate(zip(rows, ys)):
            # label above the upper of the recall/precision pair, below the lower one; F1 always above
            other = r[2] if idx == 1 else r[1]
            above = idx == 3 or yi >= other
            ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(0, 7 if above else -12),
                        ha="center", fontsize=6.5, color=color,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    b = labels.index("Model B\n(seed 42)")
    ax.axvspan(b - 0.4, b + 0.4, color="#f0f0f0", zorder=0)
    ax.text(b, 0.335, "retained for pipeline", ha="center", fontsize=7.5, style="italic")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0.30, 0.82)
    ax.set_ylabel("Score on validation split")
    ax.set_title("Six classifier configurations evaluated on the validation split (1,206 crops)")
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    ax.legend(loc="upper left", frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    for r in rows:
        print(f"{r[0].replace(chr(10), ' '):22s} recall_fp={r[1]:.3f} precision_fp={r[2]:.3f} macro_f1={r[3]:.4f}")
    print(f"Figure: {OUT.relative_to(cfg.REPO_ROOT)}")


if __name__ == "__main__":
    main()
