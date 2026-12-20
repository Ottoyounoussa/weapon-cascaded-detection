"""Rend figures/qualitative_examples_v3.png : grille 6 colonnes x 2 rangees
(6 exemples x 2 panneaux baseline|pipeline), a partir de la selection
purement automatique de data/qualitative_selection.json (reutilisee telle
quelle, aucune re-selection).

Positionnement explicite des axes (pas de gridspec/tight_layout automatique)
pour garantir : pas de texte tronque, pas d'espace vide massif entre les
rangees, marges maitrisees. v3 corrige par rapport a v2 : visibilite de la
GT manquee (FAILURE 1), zoom + visualisation du rejet (FAILURE 2), labels
FAILURE clarifies, et l'espace vertical entre rangees (cause reelle :
letterboxing imshow du a l'aspect ratio, corrige par set_aspect("auto")).
Les 4 premiers exemples (SUCCESS x2, PRESERVED x2) sont inchanges.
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
SELECTION_JSON = VIDEO_TEMPORAL_ROOT / "data" / "qualitative_selection.json"
TEST_IMAGES_DIR = VIDEO_TEMPORAL_ROOT / "datasets" / "processed_targeted" / "test" / "images"
OUT_PNG = VIDEO_TEMPORAL_ROOT / "figures" / "qualitative_examples_v3.png"

ZOOM_PAD_FRAC = 1.50  # correction 2 : padding autour de la box baseline pour le zoom

CLASS_NAMES = {0: "Handgun", 1: "Machine_Gun"}
CM_TO_INCH = 1 / 2.54
FIG_WIDTH_CM, FIG_HEIGHT_CM = 20, 12

# Short, factual titles (kept short deliberately so they fit within a
# 1/3-figure-width block at readable font size without truncation).
SHORT_TITLES = {
    "SUCCESS_STRONG_FP": {0: "Success: remote rejected", 1: "Success: phone rejected"},
    "PRESERVED_STRONG_TP": {},  # filled dynamically from class name
    "FAILURE_INSTRUCTIVE": {0: "Failure: baseline misses firearm", 1: "Failure: valid detection rejected"},
}


def load_selection():
    d = json.loads(SELECTION_JSON.read_text())
    sel = d["selection"]
    ordered = []
    for key in ["SUCCESS_STRONG_FP", "PRESERVED_STRONG_TP", "FAILURE_INSTRUCTIVE"]:
        for i, item in enumerate(sel[key]):
            ordered.append((key, i, item))
    return ordered


def example_title(kind, idx_in_kind, item):
    if kind == "PRESERVED_STRONG_TP":
        cls_name = CLASS_NAMES.get(item.get("cls"), "firearm")
        return f"Preserved: {cls_name} kept"
    return SHORT_TITLES[kind][idx_in_kind]


def is_miss_example(kind, idx_in_kind):
    return kind == "FAILURE_INSTRUCTIVE" and idx_in_kind == 0


def is_reject_example(kind, idx_in_kind):
    return kind == "FAILURE_INSTRUCTIVE" and idx_in_kind == 1


def panel_label(item, panel, kind=None, idx_in_kind=None):
    has_det = "box" in item
    if kind is not None and is_miss_example(kind, idx_in_kind):
        return "Baseline: missed" if panel == "baseline" else "Pipeline: missed"
    if kind is not None and is_reject_example(kind, idx_in_kind):
        if panel == "baseline":
            return f"Baseline detected\n({item['baseline_conf']:.2f})"
        return f"Classifier rejected\n(score {item['classifier_prob_true_firearm']:.2f})"
    if not has_det:
        return "Baseline: no det." if panel == "baseline" else "Pipeline: no det."
    if panel == "baseline":
        return f"Baseline {item['baseline_conf']:.2f}"
    prob = item["classifier_prob_true_firearm"]
    if prob >= 0.50:
        return f"Kept {prob:.2f}"
    return "Rejected"


def crop_box_with_padding(box, img_w, img_h, pad_frac):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    px, py = w * pad_frac, h * pad_frac
    return (max(0, x1 - px), max(0, y1 - py), min(img_w, x2 + px), min(img_h, y2 + py))


def draw_panel(ax, img, item, panel, kind=None, idx_in_kind=None):
    miss_case = kind is not None and is_miss_example(kind, idx_in_kind)
    reject_case = kind is not None and is_reject_example(kind, idx_in_kind)

    crop_origin = (0, 0)
    display_img = img
    if reject_case:
        # Correction 2 : zoom identique sur les deux panneaux, centre sur la
        # box baseline avec 150% de padding.
        cx1, cy1, cx2, cy2 = crop_box_with_padding(item["box"], img.width, img.height, ZOOM_PAD_FRAC)
        display_img = img.crop((cx1, cy1, cx2, cy2))
        crop_origin = (cx1, cy1)

    ax.imshow(display_img)
    ax.set_aspect("auto")  # remplit le panneau sans letterboxing (cause du grand espace vertical)

    ox, oy = crop_origin

    gt_boxes = item.get("gt_boxes", [])
    for cls_id, box in gt_boxes:
        x1, y1, x2, y2 = box
        x1, y1, x2, y2 = x1 - ox, y1 - oy, x2 - ox, y2 - oy
        lw = 2.5 if miss_case else 1.5
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=lw, edgecolor="#2196F3",
                                facecolor="none", linestyle="--"))
        if miss_case:
            ax.text(x1, y1 - 4, "GT (missed)", color="#2196F3", fontsize=7, fontweight="bold",
                    ha="left", va="bottom")

    has_det = "box" in item
    if has_det:
        cls_id = item["cls"]
        x1, y1, x2, y2 = item["box"]
        x1, y1, x2, y2 = x1 - ox, y1 - oy, x2 - ox, y2 - oy
        gt_iou = item.get("gt_iou", 0.0)
        is_tp = gt_iou >= 0.5

        if panel == "baseline":
            if reject_case:
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=4, edgecolor="#1a9e1a", facecolor="none"))
            else:
                color = "#1a9e1a" if is_tp else "#d62728"
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=3, edgecolor=color, facecolor="none"))
        else:
            if reject_case:
                # Correction 2 : montrer visuellement ce qui a ete rejete
                # (pointilles rouges + label), plutot que l'absence de box.
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=3, edgecolor="#d62728",
                                        facecolor="none", linestyle="--"))
                ax.text(x1, y1 - 4, "Rejected", color="#d62728", fontsize=7.5, fontweight="bold",
                        ha="left", va="bottom")
            else:
                prob = item["classifier_prob_true_firearm"]
                if prob >= 0.50:
                    color = "#1a9e1a" if is_tp else "#d62728"
                    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=3, edgecolor=color, facecolor="none"))

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#bbbbbb")
        spine.set_linewidth(0.6)


def main():
    ordered = load_selection()
    assert len(ordered) == 6, f"Expected 6 examples, got {len(ordered)}"

    fig_w_in = FIG_WIDTH_CM * CM_TO_INCH
    fig_h_in = FIG_HEIGHT_CM * CM_TO_INCH
    fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=300, facecolor="white")

    # --- Layout constants, all in figure-fraction coordinates ---
    left_margin, right_margin = 0.01, 0.01
    n_blocks_per_row = 3
    block_gap = 0.008
    usable_w = 1 - left_margin - right_margin - (n_blocks_per_row - 1) * block_gap
    block_w = usable_w / n_blocks_per_row
    panel_gap = 0.006
    panel_w = (block_w - panel_gap) / 2

    main_title_h = 0.065
    row_gap = 0.010  # correction 4 : layout resserre (etait 0.015 + letterboxing image, cf. set_aspect("auto") ci-dessus)
    row_h = (1 - main_title_h - row_gap) / 2
    title_h = 0.058
    label_h = 0.045
    img_h = row_h - title_h - label_h

    fig.text(0.5, 1 - main_title_h / 2, "Qualitative behavior of the two-stage cascade",
              ha="center", va="center", fontsize=13, fontweight="bold")

    for pos, (kind, idx_in_kind, item) in enumerate(ordered):
        row = pos // 3
        block = pos % 3
        row_top = 1 - main_title_h - row * (row_h + row_gap)
        block_left = left_margin + block * (block_w + block_gap)

        title = example_title(kind, idx_in_kind, item)
        fig.text(block_left + block_w / 2, row_top - title_h * 0.35, title,
                  ha="center", va="center", fontsize=9.5, fontweight="bold")

        img_path = TEST_IMAGES_DIR / item["frame"]
        img = Image.open(img_path).convert("RGB")

        # Le libelle du cas "valid detection rejected" tient sur 2 lignes
        # (texte plus long, cf. correction 3) : on lui reserve une zone de
        # label plus haute, avec une image legerement plus basse en
        # contrepartie, pour ce bloc uniquement.
        this_label_h = label_h * 1.8 if is_reject_example(kind, idx_in_kind) else label_h
        this_img_h = row_h - title_h - this_label_h
        label_fontsize = 9

        for panel_idx, panel in enumerate(["baseline", "pipeline"]):
            panel_left = block_left + panel_idx * (panel_w + panel_gap)
            label_top = row_top - title_h
            img_top = label_top - this_label_h

            fig.text(panel_left + panel_w / 2, label_top - this_label_h * 0.5,
                      panel_label(item, panel, kind, idx_in_kind),
                      ha="center", va="center", fontsize=label_fontsize)

            ax = fig.add_axes([panel_left, img_top - this_img_h, panel_w, this_img_h])
            draw_panel(ax, img, item, panel, kind, idx_in_kind)

    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    plt.close(fig)

    saved = Image.open(OUT_PNG)
    print(f"Saved: {OUT_PNG}")
    print(f"Pixel size: {saved.size[0]}x{saved.size[1]} at 300 DPI = "
          f"{saved.size[0]/300*2.54:.2f}cm x {saved.size[1]/300*2.54:.2f}cm")


if __name__ == "__main__":
    main()
