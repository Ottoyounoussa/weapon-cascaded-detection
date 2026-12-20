"""Rend figures/classifier_strengths.png : 6 cas ou le classifier corrige
le baseline (FP rejetes correctement), grille 6 colonnes x 2 rangees.
Reutilise le layout explicite valide dans render_qualitative_figure.py
(v3) : positionnement d'axes explicite + set_aspect("auto") pour eviter le
letterboxing/l'espace vertical excessif.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

VIDEO_TEMPORAL_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
SELECTION_JSON = VIDEO_TEMPORAL_ROOT / "data" / "strong_wins_selection.json"
TEST_IMAGES_DIR = VIDEO_TEMPORAL_ROOT / "datasets" / "processed_targeted" / "test" / "images"
OUT_PNG = VIDEO_TEMPORAL_ROOT / "figures" / "classifier_strengths.png"

CM_TO_INCH = 1 / 2.54
FIG_WIDTH_CM, FIG_HEIGHT_CM = 20, 12


def load_selection():
    d = json.loads(SELECTION_JSON.read_text())
    sel = d["selection"]
    ordered = []
    for key in ["CAT1_HIGH_CONF_REJECTED", "CAT2_DOMINANT_OBJECT_HANDLED", "CAT3_DIFFICULT_SCENE_HANDLED"]:
        for item in sel[key]:
            ordered.append((key, item))
    return ordered


def example_title(kind, item):
    objs = item.get("coco_objects", [])
    obj = objs[0] if objs else "object"
    if kind == "CAT1_HIGH_CONF_REJECTED":
        return f"High-conf FP rejected: {obj}"
    if kind == "CAT2_DOMINANT_OBJECT_HANDLED":
        return f"Trompeur handled: {obj}"
    if kind == "CAT3_DIFFICULT_SCENE_HANDLED":
        return "Complex scene: FP rejected"
    return ""


def draw_panel(ax, img, item, panel):
    ax.imshow(img)
    ax.set_aspect("auto")

    x1, y1, x2, y2 = item["box"]
    if panel == "baseline":
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=3, edgecolor="#d62728", facecolor="none"))
    else:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=3, edgecolor="#d62728",
                                facecolor="none", linestyle="--"))
        # Le label "Rejected" doit rester dans les bornes de l'image : si la
        # box est proche du bord droit, ancrer le texte a droite (se
        # terminant a x2) plutot qu'a gauche (partant de x1), pour eviter
        # qu'il ne soit tronque par la limite de l'axe.
        if x1 > img.width * 0.7:
            ax.text(x2, y1 - 4, "Rejected", color="#d62728", fontsize=7.5, fontweight="bold", ha="right", va="bottom")
        else:
            ax.text(x1, y1 - 4, "Rejected", color="#d62728", fontsize=7.5, fontweight="bold", ha="left", va="bottom")

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#bbbbbb")
        spine.set_linewidth(0.6)


def panel_label(item, panel):
    if panel == "baseline":
        return f"Baseline {item['baseline_conf']:.2f}"
    return f"Rejected (score {item['classifier_score']:.2f})"


def main():
    ordered = load_selection()
    assert len(ordered) == 6, f"Expected 6 examples, got {len(ordered)}"

    fig_w_in = FIG_WIDTH_CM * CM_TO_INCH
    fig_h_in = FIG_HEIGHT_CM * CM_TO_INCH
    fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=300, facecolor="white")

    left_margin, right_margin = 0.01, 0.01
    n_blocks_per_row = 3
    block_gap = 0.008
    usable_w = 1 - left_margin - right_margin - (n_blocks_per_row - 1) * block_gap
    block_w = usable_w / n_blocks_per_row
    panel_gap = 0.006
    panel_w = (block_w - panel_gap) / 2

    main_title_h = 0.065
    row_gap = 0.010
    row_h = (1 - main_title_h - row_gap) / 2
    title_h = 0.058
    label_h = 0.045
    img_h = row_h - title_h - label_h

    fig.text(0.5, 1 - main_title_h / 2, "Cases where the classifier corrects the baseline",
              ha="center", va="center", fontsize=13, fontweight="bold")

    for pos, (kind, item) in enumerate(ordered):
        row = pos // 3
        block = pos % 3
        row_top = 1 - main_title_h - row * (row_h + row_gap)
        block_left = left_margin + block * (block_w + block_gap)

        title = example_title(kind, item)
        fig.text(block_left + block_w / 2, row_top - title_h * 0.35, title,
                  ha="center", va="center", fontsize=9.5, fontweight="bold")

        img_path = TEST_IMAGES_DIR / item["frame"]
        img = Image.open(img_path).convert("RGB")

        for panel_idx, panel in enumerate(["baseline", "pipeline"]):
            panel_left = block_left + panel_idx * (panel_w + panel_gap)
            label_top = row_top - title_h
            img_top = label_top - label_h

            fig.text(panel_left + panel_w / 2, label_top - label_h * 0.5, panel_label(item, panel),
                      ha="center", va="center", fontsize=9)

            ax = fig.add_axes([panel_left, img_top - img_h, panel_w, img_h])
            draw_panel(ax, img, item, panel)

    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    plt.close(fig)

    saved = Image.open(OUT_PNG)
    print(f"Saved: {OUT_PNG}")
    print(f"Pixel size: {saved.size[0]}x{saved.size[1]} at 300 DPI = "
          f"{saved.size[0]/300*2.54:.2f}cm x {saved.size[1]/300*2.54:.2f}cm")


if __name__ == "__main__":
    main()
