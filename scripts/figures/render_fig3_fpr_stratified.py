"""Fig. 3 -- stratified false positive rate at confidence 0.25, baseline vs. CONFIG-A.

Bar heights are the point estimates on the 2,358-frame test split
(results/statistics/definitive_comparison_q2_raw.json); error bars are the 95 %
percentile bootstrap intervals (1,000 resamples, seed 42) from
results/statistics/ci_metrics_config_a.json. A category is marked when the two
95 % intervals do not overlap.
Output: figures/fig3_fpr_stratified.png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as cfg  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STATS = cfg.REPO_ROOT / "results" / "statistics"
OUT = cfg.REPO_ROOT / "figures" / "fig3_fpr_stratified.png"
CM = 1 / 2.54
THR = "0.25"
# Category identifiers as stored in the data files, with display labels and test-split sizes.
CATEGORIES = [("confusion_sans_arme", "Confusable object,\nno firearm", 471),
              ("confusion_pure", "Firearm +\nconfusable object", 579),
              ("armes_propres", "Firearm,\nno confusable object", 905),
              ("background_pur", "Background\nonly", 403)]
POINT_KEYS = {"baseline": "baseline@0.25", "pipeline": "pipeline CONFIG-A (baseline@0.25+classifier)"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600,
})


def main():
    point = json.load(open(STATS / "definitive_comparison_q2_raw.json"))["configs"]
    ci = json.load(open(STATS / "ci_metrics_config_a.json"))["in_domain"]
    fig, ax = plt.subplots(figsize=(16 * CM, 10 * CM))
    x = np.arange(len(CATEGORIES))
    w = 0.36
    styles = {"baseline": ("Baseline YOLOv8s", "#9e9e9e", -w / 2),
              "pipeline": ("CONFIG-A (YOLOv8s + ResNet18 verifier)", "#2166ac", w / 2)}
    tops = {}
    for system, (label, color, dx) in styles.items():
        vals, lo, hi = [], [], []
        for cat, _, _ in CATEGORIES:
            v = 100 * point[POINT_KEYS[system]]["fpr_by_category"][cat]
            c = ci[system]["fpr_by_category"][cat][THR]
            vals.append(v)
            lo.append(v - 100 * c["ci95_low"])
            hi.append(100 * c["ci95_high"] - v)
        bars = ax.bar(x + dx, vals, w, color=color, edgecolor="black", linewidth=0.5, label=label,
                      yerr=[lo, hi], capsize=3, error_kw={"linewidth": 0.8})
        for xi, v, h in zip(x + dx, vals, hi):
            ax.text(xi, v + h + 0.15, f"{v:.2f}", ha="center", fontsize=7)
        tops[system] = [v + h for v, h in zip(vals, hi)]
    for i, (cat, _, _) in enumerate(CATEGORIES):
        b = ci["baseline"]["fpr_by_category"][cat][THR]
        p = ci["pipeline"]["fpr_by_category"][cat][THR]
        separated = p["ci95_high"] < b["ci95_low"] or b["ci95_high"] < p["ci95_low"]
        print(f"{cat:20s} baseline CI [{100*b['ci95_low']:.2f}, {100*b['ci95_high']:.2f}]  "
              f"CONFIG-A CI [{100*p['ci95_low']:.2f}, {100*p['ci95_high']:.2f}]  non-overlapping={separated}")
        if separated:
            y = max(tops["baseline"][i], tops["pipeline"][i]) + 0.75
            ax.plot([i - w / 2, i + w / 2], [y, y], color="black", linewidth=0.8)
            ax.text(i, y + 0.1, "***", ha="center", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lab}\n(n = {n})" for _, lab, n in CATEGORIES])
    ax.set_ylabel("False Positive Rate (%)")
    ax.set_ylim(0, 10)
    ax.set_title("False positive rate by frame category at confidence 0.25 (test split, n = 2,358)")
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    ax.legend(loc="upper right", frameon=False)
    ax.text(0.99, 0.80, "Error bars: 95 % bootstrap CI\n*** non-overlapping 95 % CIs",
            transform=ax.transAxes, ha="right", va="top", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    print(f"Figure: {OUT.relative_to(cfg.REPO_ROOT)}")


if __name__ == "__main__":
    main()
