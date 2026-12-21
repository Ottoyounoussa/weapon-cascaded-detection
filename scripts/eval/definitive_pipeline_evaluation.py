"""Definitive evaluation of CONFIG-A (baseline conf>=0.25 + classifier@0.50)
and CONFIG-B (baseline conf>=0.10 + classifier@0.50) on the full test set
(2358 frames), to resolve the inconsistency between PIPELINE_MODEL_B_COMPARISON.md
(CONFIG-A, 2.12%) and CONCURRENT_BASELINE_COMPARISON.md/CONFIDENCE_INTERVALS.md
(CONFIG-B, 4.00-4.03%) on confusion_sans_arme.

Reuses experiments/pipeline_raw_cache.json (baseline Model B inference at
conf=0.05 floor + classifier probabilities already computed by
compare_thresholded_baseline.py): no new GPU inference, no
retraining, same checkpoints as those used to produce this cache.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from ultralytics.utils.metrics import ap_per_class, box_iou

VIDEO_TEMPORAL_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
CACHE_JSON = VIDEO_TEMPORAL_ROOT / "experiments" / "pipeline_raw_cache.json"
OUT_JSON = VIDEO_TEMPORAL_ROOT / "docs" / "DEFINITIVE_PIPELINE_METRICS.json"

CLASSIFIER_DECISION_THRESHOLD = 0.50
CATEGORIES = ["confusion_sans_arme", "confusion_pure", "armes_propres", "background_pur"]
IOU_THRESHOLDS_MAP = np.linspace(0.5, 0.95, 10)
CLASS_NAMES = {0: "Handgun", 1: "Machine_Gun"}
THRESHOLDS_STRATIFIED = [0.25, 0.10, 0.05]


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


def evaluate_config(frames, entry_threshold):
    """entry_threshold: baseline confidence threshold applied IN ADDITION to
    the classifier (defines CONFIG-A if 0.25, CONFIG-B if 0.10)."""
    def keep(det):
        c, b, cf, pfp = det
        return cf >= entry_threshold and pfp < CLASSIFIER_DECISION_THRESHOLD

    fpr_by_cat_by_thr = {cat: {} for cat in CATEGORIES}
    for report_thr in THRESHOLDS_STRATIFIED:
        by_cat = {cat: {"n_frames": 0, "n_with_fp": 0} for cat in CATEGORIES}
        for frame in frames:
            cat = frame["category"]
            if cat not in by_cat:
                continue
            gt_boxes = [(c, tuple(b)) for c, b in frame["gt"]]
            preds = [(c, tuple(b), cf) for c, b, cf, pfp in frame["dets"]
                     if cf >= report_thr and cf >= entry_threshold and pfp < CLASSIFIER_DECISION_THRESHOLD]
            by_cat[cat]["n_frames"] += 1
            if match_and_count_fp(preds, gt_boxes) > 0:
                by_cat[cat]["n_with_fp"] += 1
        for cat in CATEGORIES:
            v = by_cat[cat]
            fpr_by_cat_by_thr[cat][str(report_thr)] = v["n_with_fp"] / v["n_frames"] if v["n_frames"] else 0.0

    all_preds, all_targets = [], []
    n_detections = 0
    for img_idx, frame in enumerate(frames):
        for c, b in frame["gt"]:
            all_targets.append((img_idx, c, tuple(b)))
        for c, b, cf, pfp in frame["dets"]:
            if keep((c, b, cf, pfp)):
                all_preds.append((img_idx, c, tuple(b), cf))
                n_detections += 1
    map_metrics = compute_map(all_preds, all_targets)

    return {
        "entry_threshold": entry_threshold,
        "fpr_by_category_by_report_threshold": fpr_by_cat_by_thr,
        "n_detections": n_detections,
        **map_metrics,
    }


def main():
    frames = json.loads(CACHE_JSON.read_text())
    print(f"Loaded {len(frames)} cached frames")

    config_a = evaluate_config(frames, 0.25)
    config_b = evaluate_config(frames, 0.10)
    config_c = evaluate_config(frames, 0.05)  # = inference floor, no additional threshold

    print("=== CONFIG-A (baseline>=0.25 + classifier@0.50) ===")
    print(json.dumps(config_a, indent=2))
    print("\n=== CONFIG-B (baseline>=0.10 + classifier@0.50) ===")
    print(json.dumps(config_b, indent=2))
    print("\n=== CONFIG-C (baseline>=0.05 floor + classifier@0.50, = 'Model B seul' configuration) ===")
    print(json.dumps(config_c, indent=2))

    # Cross-check: precision/recall consistency (recall = TP/(TP+FN), must be <= 1, >0)
    for name, cfg in [("CONFIG-A", config_a), ("CONFIG-B", config_b), ("CONFIG-C", config_c)]:
        assert 0 <= cfg["precision"] <= 1, f"{name} precision out of bounds"
        assert 0 <= cfg["recall"] <= 1, f"{name} recall out of bounds"
        assert cfg["n_detections"] > 0, f"{name} has no detections"
    print("\nCross-checks passed (precision/recall in [0,1], detections > 0)")

    OUT_JSON.write_text(json.dumps({"CONFIG-A": config_a, "CONFIG-B": config_b, "CONFIG-C": config_c}, indent=2))
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
