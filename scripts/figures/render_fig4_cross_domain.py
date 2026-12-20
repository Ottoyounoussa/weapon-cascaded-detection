"""Fig. 4 -- cross-domain false-alarm rate on AI Weapons (256 replica photographs).

An image is a false alarm when at least one detection is kept. Rates come from
results/cross_domain/crossdomain_ai_weapons_model_b_summary.json; counts are rate x 256;
relative reductions are computed from the counts (e.g. 1 - 17/37 = 54.1 %). Error bars
are the 95 % percentile bootstrap intervals from results/statistics/ci_metrics_config_a.json.
Output: figures/fig4_cross_domain.png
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

SUMMARY = cfg.REPO_ROOT / "results" / "cross_domain" / "crossdomain_ai_weapons_model_b_summary.json"
CI = cfg.REPO_ROOT / "results" / "statistics" / "ci_metrics_config_a.json"
OUT = cfg.REPO_ROOT / "figures" / "fig4_cross_domain.png"
CM = 1 / 2.54
THRESHOLDS = ["0.25", "0.1", "0.05"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600,
})


def main():
    g = json.load(open(SUMMARY))["global"]
    ci = json.load(open(CI))["cross_domain_ai_weapons"]
    fig, ax = plt.subplots(figsize=(16 * CM, 10 * CM))
    x = np.arange(len(THRESHOLDS))
    w = 0.36
    counts = {}
    for system, key, label, color, dx in [
            ("baseline", "baseline_fpr", "Baseline YOLOv8s", "#9e9e9e", -w / 2),
            ("pipeline", "pipeline_fpr", "Pipeline (CONFIG-A, Model B)", "#2166ac", w / 2)]:
        vals, lo, hi, cnt = [], [], [], []
        for t in THRESHOLDS:
            n = g[t]["n"]
            k = round(g[t][key] * n)
            assert abs(k / n - g[t][key]) < 1e-12
            v = 100 * k / n
            c = ci[system][t]
            vals.append(v); cnt.append(k)
            lo.append(v - 100 * c["ci95_low"]); hi.append(100 * c["ci95_high"] - v)
        ax.bar(x + dx, vals, w, color=color, edgecolor="black", linewidth=0.5, label=label,
               yerr=[lo, hi], capsize=3, error_kw={"linewidth": 0.8})
        for xi, v, h, k in zip(x + dx, vals, hi, cnt):
            ax.text(xi, v + h + 0.5, f"{v:.2f} %\n({k}/{n})", ha="center", fontsize=7)
        counts[system] = cnt
    for i, t in enumerate(THRESHOLDS):
        b, p = counts["baseline"][i], counts["pipeline"][i]
        red = 100 * (p - b) / b
        top = 100 * ci["baseline"][t]["ci95_high"] + 6.0
        ax.text(i, top, f"{red:.1f} %", ha="center", fontsize=9, fontweight="bold", color="#1b7837")
        print(f"thr {t:5s} baseline {b}/256  pipeline {p}/256  reduction {red:.1f} %")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Confidence {float(t):.2f}" for t in THRESHOLDS])
    ax.set_ylabel("False-alarm rate (% of images)")
    ax.set_ylim(0, 50)
    ax.set_title("Cross-domain false-alarm rate on AI Weapons (256 replica images, no retraining)")
    ax.grid(axis="y", linewidth=0.4, alpha=0.5)
    ax.legend(loc="upper left", frameon=False)
    ax.text(0.015, 0.80, "Error bars: 95 % bootstrap CI", transform=ax.transAxes,
            ha="left", va="top", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    print(f"Figure: {OUT.relative_to(cfg.REPO_ROOT)}")


if __name__ == "__main__":
    main()
