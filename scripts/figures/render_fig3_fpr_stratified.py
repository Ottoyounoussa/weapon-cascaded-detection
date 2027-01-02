"""Fig. 3 -- stratified false positive rate at confidence 0.25, baseline vs. CONFIG-A.

Bar heights are the point estimates on the 2,358-frame test split; error bars are the 95 % video-level
percentile bootstrap intervals (clips resampled within each category, 1,000 resamples, seed 42), read from
results/statistics/video_level_ci.json (written by scripts/video_level_ci.py). Point estimates are printed
above the bars. The relative reduction of CONFIG-A with respect to the baseline is printed below each
category; it is shown in grey (#B0B0B0) when the 95 % interval of the paired per-video difference
(CONFIG-A - baseline) includes 0, in dark grey (#444444) otherwise. Palette: baseline #4A6572,
CONFIG-A #D97A3E.

Note on reproducibility: deterministic byte-identical output requires
a pinned environment (matplotlib, fontconfig, backend). The reference
MD5 5e2fee064f3862f37aed2f944218c9a7 was produced in the environment
documented in requirements.txt (Python 3.10.19, matplotlib 3.10.8, numpy 2.2.6,
Agg backend, sans-serif font resolving to Liberation Sans; see REPRODUCIBILITY.md).

Usage: python scripts/figures/render_fig3_fpr_stratified.py [--video-ci results/statistics/video_level_ci.json]
                                                            [--out figures/fig3_fpr_stratified.png]
"""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.transforms import blended_transform_factory
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--video-ci", default=str(ROOT / "results" / "statistics" / "video_level_ci.json"))
ap.add_argument("--out", default=str(ROOT / "figures" / "fig3_fpr_stratified.png"))
args = ap.parse_args()

CM = 1 / 2.54
# Identifier in the data files -> name used in the article
CATEGORIES = [("confusion_sans_arme", "confusion_without_gun"),
              ("confusion_pure", "confusion_pure"),
              ("armes_propres", "clean_firearms"),
              ("background_pur", "pure_background")]
# key, legend label (bold part, regular part), bar colour, error-bar / value colour
SYSTEMS = [("baseline@0.25", "Baseline YOLOv8s", "(conf ≥ 0.25)", "#4A6572", "#2E4049"),
           ("CONFIG-A", "CONFIG-A", "(YOLOv8s + ResNet18 verifier)", "#D97A3E", "#A4531F")]
TEXT_DARK, TEXT_MID, AXIS_GREY, GRID_GREY = "#222222", "#6B6B6B", "#8A8A8A", "#E3E3E3"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 10, "axes.labelsize": 11.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "legend.fontsize": 10, "axes.edgecolor": AXIS_GREY, "axes.linewidth": 0.8,
    "xtick.color": AXIS_GREY, "ytick.color": AXIS_GREY, "xtick.labelcolor": TEXT_DARK,
    "ytick.labelcolor": TEXT_DARK, "axes.labelcolor": TEXT_DARK,
})

d = json.loads(Path(args.video_ci).read_text())
rates, sizes, diffs = d["rates"], d["videos_per_category"], d["paired_differences_pp"]

fig, ax = plt.subplots(figsize=(20 * CM, 11 * CM))
x = np.arange(len(CATEGORIES)) * 1.0
w = 0.34
points = {}
for k, (key, _, _, color, dark) in enumerate(SYSTEMS):
    dx = (k - 0.5) * w
    v = np.array([rates[c][key]["point_pct"] for c, _ in CATEGORIES])
    lo = np.array([rates[c][key]["ci_video_pct"][0] for c, _ in CATEGORIES])
    hi = np.array([rates[c][key]["ci_video_pct"][1] for c, _ in CATEGORIES])
    points[key] = v
    ax.bar(x + dx, v, w, color=color, edgecolor="white", linewidth=0.5, zorder=2)
    ax.errorbar(x + dx, v, yerr=[v - lo, hi - v], fmt="none", ecolor=dark, elinewidth=1.0,
                capsize=3.5, capthick=1.0, zorder=3)
    for xi, vi, hii in zip(x + dx, v, hi):
        ax.annotate(f"{vi:.2f}%", (xi, hii), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=10, fontweight="bold", color=dark, zorder=4)

# Category labels: name (italic monospace), sizes (grey), relative reduction (italic, dark grey)
tr = blended_transform_factory(ax.transData, ax.transAxes)
base, conf = points["baseline@0.25"], points["CONFIG-A"]
for i, (c, name) in enumerate(CATEGORIES):
    red = 100 * (conf[i] - base[i]) / base[i]
    # Reduction greyed out when the 95 % CI of the paired per-video difference includes 0
    lo_d, hi_d = diffs[c]["CONFIG-A - baseline@0.25"]["ci_video"]
    sig = hi_d < 0 or lo_d > 0
    ax.annotate(name, (x[i], 0), xycoords=tr, xytext=(0, -8), textcoords="offset points", ha="center",
                va="top", fontsize=10, family="DejaVu Sans Mono", style="italic", color=TEXT_DARK)
    ax.annotate(f"({sizes[c]['frames']} frames, {sizes[c]['videos']} clips)", (x[i], 0), xycoords=tr,
                xytext=(0, -22), textcoords="offset points", ha="center", va="top", fontsize=9, color=TEXT_MID)
    ax.annotate(f"\u2212{abs(red):.0f}%", (x[i], 0), xycoords=tr, xytext=(0, -35), textcoords="offset points",
                ha="center", va="top", fontsize=9, style="italic", color="#444444" if sig else "#B0B0B0")
ax.set_xticks(x)
ax.set_xticklabels([])
ax.tick_params(axis="x", length=0)
ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)

ax.set_ylabel("False positive rate (%)", labelpad=6)
ax.set_ylim(0, 12)
ax.set_yticks(range(0, 13, 2))
ax.tick_params(axis="y", length=3, width=0.8)
ax.yaxis.grid(True, color=GRID_GREY, linewidth=0.3)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

rows = []
for _, bold, reg, col, _ in SYSTEMS:
    sw = DrawingArea(11, 11, 0, 0)
    sw.add_artist(Rectangle((0, 0), 11, 11, facecolor=col, edgecolor="white", linewidth=0.5))
    rows.append(HPacker(children=[sw, TextArea(bold, textprops=dict(fontsize=10, fontweight="bold", color=TEXT_DARK)),
                                  TextArea(reg, textprops=dict(fontsize=10, color=TEXT_DARK))],
                        align="center", pad=0, sep=4))
legend_box = VPacker(children=rows, align="left", pad=0, sep=6)
leg = AnchoredOffsetbox(loc="upper right", child=legend_box, bbox_to_anchor=(1.0, 1.0), bbox_transform=ax.transAxes,
                        frameon=True, pad=0.55, borderpad=0.0)
leg.patch.set(edgecolor="#D0D0D0", linewidth=0.5, boxstyle="square,pad=0")
ax.add_artist(leg)
fig.subplots_adjust(left=0.075, right=0.99, top=0.97, bottom=0.2)
fig.canvas.draw()
bb = leg.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
ax.text(bb.x1, bb.y0 - 0.03, "Error bars: 95% video-level bootstrap CIs (1000 resamples).\n"
        "See Table 3 for paired per-video differences and significance.",
        transform=ax.transAxes, ha="right", va="top", fontsize=9, color=TEXT_MID, linespacing=1.35)

fig.savefig(args.out, dpi=600, facecolor="white", metadata={"Software": None}, pil_kwargs={"optimize": False})
Image.open(args.out).convert("RGB").save(args.out, dpi=(600, 600))  # opaque RGB, lossless
for (c, name), b, a in zip(CATEGORIES, base, conf):
    print(f"{name:22s} {b:.2f}% -> {a:.2f}%  ({100 * (a - b) / b:+.2f}%)")
print(f"Figure: {args.out}")
