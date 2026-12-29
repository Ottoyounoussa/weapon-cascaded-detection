"""Fig. 5 -- Pareto front of mean false positive rate (four categories) vs. global recall.

Input: results/statistics/pareto_v2_raw.json (test split, confidence 0.25 entry threshold
for the pipelines). The non-dominated set is recomputed here and checked against the
'pareto_front' list stored in the file.
Output: figures/fig5_pareto_tradeoff.png
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as cfg  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC = cfg.REPO_ROOT / "results" / "statistics" / "pareto_v2_raw.json"
OUT = cfg.REPO_ROOT / "figures" / "fig5_pareto_four_thresholds.png"  # earlier version; the current Fig. 5 is made by scripts/make_fig5_pareto.py
CM = 1 / 2.54
# key in the data file -> (display name, marker, colour, label offset in points)
POINTS = {
    "baseline@0.1": ("Baseline @ 0.10", "o", "#d9d9d9", (-12, 8)),
    "baseline@0.25": ("Baseline @ 0.25", "o", "#bdbdbd", (-12, 8)),
    "baseline@0.5": ("Baseline @ 0.50", "o", "#7f7f7f", (6, -24)),
    "baseline@0.75": ("Baseline @ 0.75", "o", "#404040", (-8, 8)),
    "pipeline CONFIG-A (baseline@0.25+classifier)": ("CONFIG-A", "*", "#2166ac", (-8, 10)),
    "pipeline CONFIG-A-CONSERVATIVE (bypass>=0.75)": ("CONFIG-A-Conservative", "D", "#b2182b", (-20, 9)),
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600,
})


def dominated(n, cfgs):
    a = cfgs[n]
    return any(b["mean_fpr"] <= a["mean_fpr"] and b["recall"] >= a["recall"]
               and (b["mean_fpr"] < a["mean_fpr"] or b["recall"] > a["recall"])
               for m, b in cfgs.items() if m != n)


def main():
    data = json.load(open(SRC))
    cfgs = data["configs"]
    front = [n for n in cfgs if not dominated(n, cfgs)]
    assert sorted(front) == sorted(data["pareto_front"]), (front, data["pareto_front"])
    fig, ax = plt.subplots(figsize=(16 * CM, 10 * CM))
    fr = sorted(front, key=lambda n: cfgs[n]["recall"])
    ax.plot([cfgs[n]["recall"] for n in fr], [100 * cfgs[n]["mean_fpr"] for n in fr],
            linestyle="--", color="#e6ab02", linewidth=1.0, zorder=1, label="Pareto front")
    for key, (name, marker, color, off) in POINTS.items():
        c = cfgs[key]
        on = key in front
        ax.scatter(c["recall"], 100 * c["mean_fpr"], marker=marker, s=150 if marker == "*" else 60,
                   color=color, edgecolor="#e6ab02" if on else "black", linewidth=2.0 if on else 0.6, zorder=3)
        ax.annotate(f"{name}\n({c['recall']:.3f}, {100 * c['mean_fpr']:.2f} %)", (c["recall"], 100 * c["mean_fpr"]),
                    textcoords="offset points", xytext=off, ha="right" if off[0] < 0 else "left", fontsize=7)
        print(f"{name:24s} recall={c['recall']:.4f} mean_fpr={100 * c['mean_fpr']:.2f} % non_dominated={on}")
    ax.scatter([], [], marker="o", s=60, color="white", edgecolor="#e6ab02", linewidth=2.0,
               label="Non-dominated configuration")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Mean False Positive Rate (%)")
    ax.set_xlim(0.765, 0.895)
    ax.set_ylim(0, 7)
    ax.set_title("Mean false positive rate over four categories vs. recall (test split)")
    ax.grid(linewidth=0.4, alpha=0.5)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight")
    print(f"Figure: {OUT.relative_to(cfg.REPO_ROOT)}")


if __name__ == "__main__":
    main()
