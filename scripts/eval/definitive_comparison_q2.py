"""Comparaison definitive a 7 configurations (4 baseline seuille + CONFIG-A/B/C
du pipeline) sur le test set complet, pour trancher si le framework de
re-verification domine (au moins partiellement) un point du baseline
seuille, et identifier le veritable front de Pareto FP-R vs recall.

Reutilise experiments/pipeline_raw_cache.json (aucune nouvelle inference).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics.utils.metrics import ap_per_class, box_iou

VIDEO_TEMPORAL_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
CACHE_JSON = VIDEO_TEMPORAL_ROOT / "experiments" / "pipeline_raw_cache.json"
DEFINITIVE_JSON = VIDEO_TEMPORAL_ROOT / "docs" / "DEFINITIVE_PIPELINE_METRICS.json"
OUT_MD = VIDEO_TEMPORAL_ROOT / "docs" / "DEFINITIVE_COMPARISON_Q2.md"
OUT_FIG = VIDEO_TEMPORAL_ROOT / "figures" / "pareto_comparison.png"

CATEGORIES = ["confusion_sans_arme", "confusion_pure", "armes_propres", "background_pur"]
IOU_THRESHOLDS_MAP = np.linspace(0.5, 0.95, 10)
CLASS_NAMES = {0: "Handgun", 1: "Machine_Gun"}


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def match_and_count_fp(preds, gt_boxes):
    used_gt = [False] * len(gt_boxes)
    n_fp = 0
    for cls_id, box, conf in preds:
        best_iou, best_j = 0.0, -1
        for j, (gcls, gbox) in enumerate(gt_boxes):
            if used_gt[j] or gcls != cls_id:
                continue
            v = iou(box, gbox)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= 0.5:
            used_gt[best_j] = True
        else:
            n_fp += 1
    return n_fp


def compute_map(all_preds, all_targets):
    if not all_preds:
        return {"map50": 0.0, "map": 0.0, "precision": 0.0, "recall": 0.0}
    by_image_gt = defaultdict(list)
    for img_idx, cls_id, box in all_targets:
        by_image_gt[img_idx].append((cls_id, box))
    preds_sorted = sorted(all_preds, key=lambda p: -p[3])
    n = len(preds_sorted)
    tp = np.zeros((n, len(IOU_THRESHOLDS_MAP)), dtype=bool)
    conf = np.array([p[3] for p in preds_sorted])
    pred_cls = np.array([p[1] for p in preds_sorted])
    target_cls = np.array([t[1] for t in all_targets]) if all_targets else np.array([])
    used_matrix = {k: np.zeros((len(v), len(IOU_THRESHOLDS_MAP)), dtype=bool) for k, v in by_image_gt.items()}
    for i, (img_idx, cls_id, box, c) in enumerate(preds_sorted):
        gts = by_image_gt.get(img_idx, [])
        if not gts:
            continue
        gt_boxes_t = torch.tensor([g[1] for g in gts], dtype=torch.float32)
        pred_box_t = torch.tensor([box], dtype=torch.float32)
        ious = box_iou(pred_box_t, gt_boxes_t).numpy()[0]
        cls_mask = np.array([g[0] == cls_id for g in gts])
        ious = np.where(cls_mask, ious, -1.0)
        for t_idx, thr in enumerate(IOU_THRESHOLDS_MAP):
            valid = (ious >= thr) & (~used_matrix[img_idx][:, t_idx])
            if valid.any():
                j = int(np.argmax(np.where(valid, ious, -1)))
                used_matrix[img_idx][j, t_idx] = True
                tp[i, t_idx] = True
    if len(target_cls) == 0:
        return {"map50": 0.0, "map": 0.0, "precision": 0.0, "recall": 0.0}
    results = ap_per_class(tp, conf, pred_cls, target_cls, names=CLASS_NAMES)
    tp_c, fp_c, p_c, r_c, f1_c, ap_c, unique_classes = results[:7]
    map50 = float(ap_c[:, 0].mean()) if len(ap_c) else 0.0
    map5095 = float(ap_c.mean()) if len(ap_c) else 0.0
    return {"map50": map50, "map": map5095,
            "precision": float(p_c.mean()) if len(p_c) else 0.0,
            "recall": float(r_c.mean()) if len(r_c) else 0.0}


def evaluate_baseline_only(frames, threshold):
    by_cat = {cat: {"n_frames": 0, "n_with_fp": 0} for cat in CATEGORIES}
    all_preds, all_targets = [], []
    for img_idx, frame in enumerate(frames):
        cat = frame["category"]
        gt_boxes = [(c, tuple(b)) for c, b in frame["gt"]]
        for c, b in gt_boxes:
            all_targets.append((img_idx, c, b))
        preds = [(c, tuple(b), cf) for c, b, cf, pfp in frame["dets"] if cf >= threshold]
        for c, b, cf in preds:
            all_preds.append((img_idx, c, b, cf))
        if cat in by_cat:
            by_cat[cat]["n_frames"] += 1
            if match_and_count_fp(preds, gt_boxes) > 0:
                by_cat[cat]["n_with_fp"] += 1
    fpr_by_cat = {cat: (v["n_with_fp"] / v["n_frames"] if v["n_frames"] else 0.0) for cat, v in by_cat.items()}
    map_metrics = compute_map(all_preds, all_targets)
    return {"fpr_by_category": fpr_by_cat, **map_metrics, "n_detections": len(all_preds)}


def evaluate_pipeline_entry(frames, entry_threshold):
    by_cat = {cat: {"n_frames": 0, "n_with_fp": 0} for cat in CATEGORIES}
    all_preds, all_targets = [], []
    for img_idx, frame in enumerate(frames):
        cat = frame["category"]
        gt_boxes = [(c, tuple(b)) for c, b in frame["gt"]]
        for c, b in gt_boxes:
            all_targets.append((img_idx, c, b))
        preds = [(c, tuple(b), cf) for c, b, cf, pfp in frame["dets"] if cf >= entry_threshold and pfp < 0.50]
        for c, b, cf in preds:
            all_preds.append((img_idx, c, b, cf))
        if cat in by_cat:
            by_cat[cat]["n_frames"] += 1
            if match_and_count_fp(preds, gt_boxes) > 0:
                by_cat[cat]["n_with_fp"] += 1
    fpr_by_cat = {cat: (v["n_with_fp"] / v["n_frames"] if v["n_frames"] else 0.0) for cat, v in by_cat.items()}
    map_metrics = compute_map(all_preds, all_targets)
    return {"fpr_by_category": fpr_by_cat, **map_metrics, "n_detections": len(all_preds)}


def main():
    frames = json.loads(CACHE_JSON.read_text())
    print(f"Loaded {len(frames)} cached frames")

    configs = {}
    for thr in [0.10, 0.25, 0.50, 0.75]:
        configs[f"baseline@{thr}"] = evaluate_baseline_only(frames, thr)
    configs["pipeline CONFIG-A (baseline@0.25+classifier)"] = evaluate_pipeline_entry(frames, 0.25)
    configs["pipeline CONFIG-B (baseline@0.10+classifier)"] = evaluate_pipeline_entry(frames, 0.10)
    configs["pipeline CONFIG-C / Model B seul (baseline@0.05+classifier)"] = evaluate_pipeline_entry(frames, 0.05)

    for name, cfg in configs.items():
        mean_fpr = float(np.mean(list(cfg["fpr_by_category"].values())))
        cfg["mean_fpr"] = mean_fpr
        print(f"{name}: mean_fpr={mean_fpr*100:.3f}% recall={cfg['recall']:.4f} map50={cfg['map50']:.4f} "
              f"fpr_confusion_sans_arme={cfg['fpr_by_category']['confusion_sans_arme']*100:.3f}%")

    # Pareto dominance check: a config dominates another if it has BOTH lower mean_fpr AND higher (or equal) recall
    names = list(configs.keys())
    dominance_matrix = {}
    for a in names:
        dominance_matrix[a] = []
        for b in names:
            if a == b:
                continue
            if configs[a]["mean_fpr"] <= configs[b]["mean_fpr"] and configs[a]["recall"] >= configs[b]["recall"] and \
               (configs[a]["mean_fpr"] < configs[b]["mean_fpr"] or configs[a]["recall"] > configs[b]["recall"]):
                dominance_matrix[a].append(b)

    pareto_front = [n for n in names if not any(
        configs[other]["mean_fpr"] <= configs[n]["mean_fpr"] and configs[other]["recall"] >= configs[n]["recall"] and
        (configs[other]["mean_fpr"] < configs[n]["mean_fpr"] or configs[other]["recall"] > configs[n]["recall"])
        for other in names if other != n
    )]
    print("\nPareto front (configs non dominees):", pareto_front)
    print("\nDominance (config -> configs qu'elle domine strictement):")
    for a, dominated in dominance_matrix.items():
        if dominated:
            print(f"  {a} domine: {dominated}")

    # Figure
    fig, ax = plt.subplots(figsize=(9, 7))
    markers = {"baseline@0.1": "o", "baseline@0.25": "o", "baseline@0.5": "o", "baseline@0.75": "o",
               "pipeline CONFIG-A (baseline@0.25+classifier)": "*",
               "pipeline CONFIG-B (baseline@0.10+classifier)": "^",
               "pipeline CONFIG-C / Model B seul (baseline@0.05+classifier)": "s"}
    colors_map = {"baseline@0.1": "#888888", "baseline@0.25": "#555555", "baseline@0.5": "#333333", "baseline@0.75": "#111111",
                  "pipeline CONFIG-A (baseline@0.25+classifier)": "#DD8452",
                  "pipeline CONFIG-B (baseline@0.10+classifier)": "#4C72B0",
                  "pipeline CONFIG-C / Model B seul (baseline@0.05+classifier)": "#55A868"}
    for name, cfg in configs.items():
        key = name if name in markers else name
        marker = markers.get(name, "D")
        color = colors_map.get(name, "black")
        size = 260 if name in pareto_front else 140
        edge = "gold" if name in pareto_front else "black"
        ax.scatter(cfg["recall"], cfg["mean_fpr"] * 100, s=size, marker=marker, color=color,
                   edgecolor=edge, linewidth=2 if name in pareto_front else 1, label=name, zorder=3 if name in pareto_front else 2)
    ax.set_xlabel("Recall global")
    ax.set_ylabel("FP-R moyen (4 categories, %)")
    ax.set_title("Front de Pareto : 7 configurations (bord dore = non dominee)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {OUT_FIG}")

    # Report
    lines = ["# Comparaison definitive a 7 configurations (Q2)\n"]
    lines.append("## Tableau comparatif\n")
    lines.append("| Configuration | FP-R moyen (4 cat.) | FP-R confusion_sans_arme | Recall global | mAP50 | Sur le front de Pareto |")
    lines.append("|---|---|---|---|---|---|")
    for name, cfg in configs.items():
        on_pareto = "Oui" if name in pareto_front else "Non"
        lines.append(f"| {name} | {cfg['mean_fpr']*100:.3f}% | {cfg['fpr_by_category']['confusion_sans_arme']*100:.3f}% | {cfg['recall']:.4f} | {cfg['map50']:.4f} | {on_pareto} |")

    lines.append("\n## Front de Pareto\n")
    lines.append(f"Configurations non dominees (aucune autre config n'est simultanement meilleure sur FP-R moyen ET recall) : {', '.join(pareto_front)}\n")

    lines.append("## Le pipeline domine-t-il un point du baseline seuille ?\n")
    pipeline_names = [n for n in names if "pipeline" in n]
    baseline_names = [n for n in names if n.startswith("baseline@")]
    any_pipeline_dominates_baseline = False
    for p in pipeline_names:
        dominated_baselines = [b for b in dominance_matrix[p] if b in baseline_names]
        if dominated_baselines:
            any_pipeline_dominates_baseline = True
            lines.append(f"- **{p}** domine strictement : {', '.join(dominated_baselines)}")
    if not any_pipeline_dominates_baseline:
        lines.append("- **Aucune configuration pipeline ne domine strictement aucune configuration baseline seuillee.**")

    lines.append("\n## Configurations pipeline sur le front de Pareto\n")
    pipeline_on_pareto = [p for p in pipeline_names if p in pareto_front]
    if pipeline_on_pareto:
        lines.append(f"Oui : {', '.join(pipeline_on_pareto)} atteignent un point de fonctionnement non domine (par aucune autre configuration testee, baseline ou pipeline).")
    else:
        lines.append("Non : aucune configuration pipeline n'atteint un point non domine ; toutes sont dominees par au moins une configuration baseline seuillee ou une autre configuration pipeline.")

    OUT_MD.write_text("\n".join(lines))
    print(f"Report: {OUT_MD}")

    result = {"configs": configs, "pareto_front": pareto_front, "dominance": dominance_matrix}
    (VIDEO_TEMPORAL_ROOT / "docs" / "definitive_comparison_q2_raw.json").write_text(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
