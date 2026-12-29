"""Generates Fig. 5 (Pareto trade-off) from pipeline_raw_cache.json.

Reads the per-system recall and mean FP-R computed from results/in_domain/pipeline_raw_cache.json
by scripts/baseline_sweep.py (results/statistics/baseline_sweep.json) and draws recall against mean
FP-R for the baseline at 12 confidence thresholds, CONFIG-A and CONFIG-A-Conservative, with the
Pareto front, the non-dominated points and the baselines that dominate CONFIG-A.

Usage: python scripts/make_fig5_pareto.py [--sweep results/statistics/baseline_sweep.json]
                                          [--out figures/fig5_pareto_tradeoff.png]
"""
import argparse
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = ["0.25", "0.44", "0.46", "0.50", "0.54", "0.56", "0.58", "0.60", "0.62", "0.64", "0.70", "0.75"]
ap = argparse.ArgumentParser()
ap.add_argument("--sweep", default=str(ROOT / "results" / "statistics" / "baseline_sweep.json"))
ap.add_argument("--out", default=str(ROOT / "figures" / "fig5_pareto_tradeoff.png"))
args = ap.parse_args()
sweep = json.loads(Path(args.sweep).read_text()); OUT = args.out
names = ["CONFIG-A", "Conservative"] + [f"baseline@{t}" for t in THRESHOLDS]
pts = {k: (sweep[k]["recall"], sweep[k]["mean_fpr_pct"]) for k in names}
A = pts["CONFIG-A"]
def dominates(p, q):  # p dominates q: recall >= and FP-R <=, one strict
    return p[0] >= q[0] and p[1] <= q[1] and (p[0] > q[0] or p[1] < q[1])
front = [k for k in pts if not any(dominates(pts[j], pts[k]) for j in pts if j != k)]
dom_A = [k for k in pts if k != "CONFIG-A" and dominates(pts[k], A)]
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(20 / 2.54, 11 / 2.54), dpi=600)
ax.add_patch(Rectangle((A[0], 0), 0.88 - A[0], A[1], color="#2ca02c", alpha=0.08, lw=0, zorder=0))
ax.text(0.8795, 0.08, "region dominating CONFIG-A\n(higher recall and lower mean FP-R)", ha="right", va="bottom", fontsize=6, color="#2a7a2a")
fr = sorted(front, key=lambda k: pts[k][0])
ax.plot([pts[k][0] for k in fr], [pts[k][1] for k in fr], ls="--", color="#555555", lw=0.9, zorder=1, label="Pareto front")
base = sorted([k for k in pts if k.startswith("base")], key=lambda k: pts[k][0])
ax.plot([pts[k][0] for k in base], [pts[k][1] for k in base], color="#4a6fa5", lw=0.6, alpha=0.5, zorder=1)
for k in base:
    x, y = pts[k]; t = k.split("@")[1]
    face = "#2ca02c" if k in dom_A else "#4a6fa5"
    ax.scatter(x, y, s=34, marker="o", c=face, edgecolors="#d4a017" if k in front else "white",
               linewidths=1.6 if k in front else 0.6, zorder=3)
    off = {"0.25": (-20, -3), "0.44": (5, 2), "0.46": (2, -11), "0.50": (3, -11), "0.54": (3, -11), "0.56": (-24, 3), "0.58": (4, -10),
                   "0.60": (-8, -11), "0.62": (-26, 2), "0.64": (3, -11), "0.70": (3, 5), "0.75": (3, 5)}[t]
    ax.annotate(t + ("*" if k in dom_A else ""), (x, y), textcoords="offset points", xytext=off, fontsize=6,
                color="#2a7a2a" if k in dom_A else "#4a6fa5")
x, y = A
ax.scatter(x, y, s=150, marker="*", c="#c0392b", edgecolors="#d4a017" if "CONFIG-A" in front else "black", linewidths=0.6, zorder=4)
ax.annotate(f"CONFIG-A\n({x:.3f}, {y:.2f}%)", (x, y), textcoords="offset points", xytext=(-8, 9), ha="right", fontsize=6.5, color="#c0392b")
x, y = pts["Conservative"]
ax.scatter(x, y, s=60, marker="D", c="#e67e22", edgecolors="#d4a017" if "Conservative" in front else "black", linewidths=1.6, zorder=4)
ax.annotate(f"Conservative\n({x:.3f}, {y:.2f}%)", (x, y), textcoords="offset points", xytext=(-6, 8), ha="right", fontsize=6.5, color="#b85c00")
ax.set_xlim(0.78, 0.88); ax.set_ylim(0, 4)
ax.set_xlabel("Recall (test split)"); ax.set_ylabel("Mean false positive rate over 4 categories (%)")
ax.grid(alpha=0.25, lw=0.5)
leg = [Line2D([], [], marker="o", ls="", color="#4a6fa5", label="Baseline YOLOv8s at confidence threshold t"),
       Line2D([], [], marker="o", ls="", color="#2ca02c", label="Baseline dominating CONFIG-A (*)"),
       Line2D([], [], marker="*", ls="", color="#c0392b", ms=10, label="CONFIG-A (verifier, entry 0.25)"),
       Line2D([], [], marker="D", ls="", color="#e67e22", label="CONFIG-A-Conservative"),
       Line2D([], [], marker="o", ls="", mfc="white", mec="#d4a017", mew=1.6, label="Non-dominated point"),
       Line2D([], [], ls="--", color="#555555", label="Pareto front")]
ax.legend(handles=leg, loc="upper left", fontsize=6, frameon=True, framealpha=0.9)
ax.set_title("Recall vs mean false positive rate: thresholded baseline sweep and verification pipelines", fontsize=7.5)
fig.tight_layout(); fig.savefig(OUT, dpi=600, facecolor="white")
print("front:", fr); print("dominate CONFIG-A:", dom_A)
