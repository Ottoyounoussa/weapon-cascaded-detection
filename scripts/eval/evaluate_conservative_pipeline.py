"""Implements and evaluates CONFIG-A-CONSERVATIVE (asymmetric rule) on the
full in-domain test set (2358 frames):

keep(d) = 1 if (baseline_conf(d) >= 0.75) OR (classifier_score(d) >= 0.50)
keep(d) = 0 otherwise

where classifier_score = P(true_firearm) = 1 - P(false_positive). The
classifier is bypassed for any detection with baseline confidence >= 0.75
(always kept); otherwise the standard classifier rule applies (CONFIG-A).

Reuses experiments/pipeline_raw_cache.json (baseline conf=0.05 floor +
Model B classifier probabilities already computed): no new GPU inference,
no retraining. Also reuses data/ci_metrics_config_a.json (CONFIG-A already
bootstrapped) for the comparison, without recomputing it.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from ultralytics.utils.metrics import ap_per_class, box_iou

VIDEO_TEMPORAL_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
CACHE_JSON = VIDEO_TEMPORAL_ROOT / "experiments" / "pipeline_raw_cache.json"
OUT_JSON = VIDEO_TEMPORAL_ROOT / "data" / "conservative_metrics.json"

N_BOOTSTRAP = 1000
SEED = 42
CATEGORIES = ["confusion_sans_arme", "confusion_pure", "armes_propres", "background_pur"]
BYPASS_THRESHOLD = 0.75
ENTRY_THRESHOLD = 0.25  # CONFIG-A entry threshold for the non-bypass branch
CLASSIFIER_DECISION_THRESHOLD = 0.50
IOU_THRESHOLDS_MAP = np.linspace(0.5, 0.95, 10)
CLASS_NAMES = {0: "Handgun", 1: "Machine_Gun"}


def keep_conservative(conf, pfp):
    classifier_score = 1 - pfp
    if conf >= BYPASS_THRESHOLD:
        return True
    if conf < ENTRY_THRESHOLD:
        return False
    return classifier_score >= CLASSIFIER_DECISION_THRESHOLD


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


def match_tp_fp(dets, gt_boxes):
    order = sorted(range(len(dets)), key=lambda i: -dets[i][2])
    used_gt = [False] * len(gt_boxes)
    result = [None] * len(dets)
    for i in order:
        cls_id, box, conf, pfp = dets[i]
        best_iou, best_j = 0.0, -1
        for j, (gcls, gbox) in enumerate(gt_boxes):
            if used_gt[j] or gcls != cls_id:
                continue
            v = iou(box, gbox)
            if v > best_iou:
                best_iou, best_j = v, j
        is_tp = best_iou >= 0.5
        if is_tp:
            used_gt[best_j] = True
        result[i] = (cls_id, box, conf, pfp, is_tp, best_iou)
    return result


def compute_map_for_indices(frames, indices):
    all_preds, all_targets = [], []
    for new_idx, orig_idx in enumerate(indices):
        frame = frames[orig_idx]
        for c, b in frame["gt"]:
            all_targets.append((new_idx, c, tuple(b)))
        for c, b, cf, pfp in frame["dets"]:
            if keep_conservative(cf, pfp):
                all_preds.append((new_idx, c, tuple(b), cf))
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


def fpr_frame(frame, report_thr):
    gt_boxes = [(c, tuple(b)) for c, b in frame["gt"]]
    preds = [(c, tuple(b), cf) for c, b, cf, pfp in frame["dets"] if cf >= report_thr and keep_conservative(cf, pfp)]
    return 1 if match_and_count_fp(preds, gt_boxes) > 0 else 0


def main():
    frames = json.loads(CACHE_JSON.read_text())
    print(f"Loaded {len(frames)} cached frames")

    # --- Point estimates ---
    n_tp_total, n_tp_rejected = 0, 0
    n_detections = 0
    for frame in frames:
        gt_boxes = [(c, tuple(b)) for c, b in frame["gt"]]
        dets = [(c, tuple(b), cf, pfp) for c, b, cf, pfp in frame["dets"] if cf >= ENTRY_THRESHOLD]
        matched = match_tp_fp(dets, gt_boxes)
        for cls_id, box, conf, pfp, is_tp, gt_iou in matched:
            if keep_conservative(conf, pfp):
                n_detections += 1
            if is_tp:
                n_tp_total += 1
                if not keep_conservative(conf, pfp):
                    n_tp_rejected += 1

    print(f"Point estimate: TP total={n_tp_total}, TP rejected={n_tp_rejected}, "
          f"rate={n_tp_rejected/n_tp_total*100:.2f}%, n_detections={n_detections}")

    point_fpr = {cat: {} for cat in CATEGORIES}
    for cat in CATEGORIES:
        cat_frames = [f for f in frames if f["category"] == cat]
        for thr in [0.25, 0.10, 0.05]:
            n_with_fp = sum(fpr_frame(f, thr) for f in cat_frames)
            point_fpr[cat][str(thr)] = n_with_fp / len(cat_frames) if cat_frames else 0.0

    point_map = compute_map_for_indices(frames, list(range(len(frames))))
    print(f"Point mAP: {point_map}")

    # --- Bootstrap ---
    rng = random.Random(SEED)
    n = len(frames)
    by_cat_indices = {cat: [i for i, f in enumerate(frames) if f["category"] == cat] for cat in CATEGORIES}
    fpr_samples = {cat: {str(thr): [] for thr in [0.25, 0.10, 0.05]} for cat in CATEGORIES}
    map50_samples, map_samples, prec_samples, recall_samples = [], [], [], []

    for b in range(N_BOOTSTRAP):
        for cat in CATEGORIES:
            idx_pool = by_cat_indices[cat]
            if not idx_pool:
                continue
            sample_idx = [rng.choice(idx_pool) for _ in range(len(idx_pool))]
            for thr in [0.25, 0.10, 0.05]:
                n_with_fp = sum(fpr_frame(frames[i], thr) for i in sample_idx)
                fpr_samples[cat][str(thr)].append(n_with_fp / len(sample_idx))
        sample_indices_global = [rng.randrange(n) for _ in range(n)]
        m = compute_map_for_indices(frames, sample_indices_global)
        map50_samples.append(m["map50"])
        map_samples.append(m["map"])
        prec_samples.append(m["precision"])
        recall_samples.append(m["recall"])

    def ci(values):
        arr = np.array(values)
        return {"mean": float(np.mean(arr)), "ci95_low": float(np.percentile(arr, 2.5)), "ci95_high": float(np.percentile(arr, 97.5))}

    bootstrap_result = {"fpr_by_category": {}, "global": {}}
    for cat in CATEGORIES:
        bootstrap_result["fpr_by_category"][cat] = {thr: ci(fpr_samples[cat][thr]) for thr in fpr_samples[cat]}
    for name, samples in [("map50", map50_samples), ("map5095", map_samples), ("precision", prec_samples), ("recall", recall_samples)]:
        bootstrap_result["global"][name] = ci(samples)

    result = {
        "config": "CONFIG-A-CONSERVATIVE (bypass>=0.75 OR classifier>=0.50, entry>=0.25)",
        "point_estimates": {
            "n_tp_total": n_tp_total, "n_tp_rejected": n_tp_rejected,
            "tp_rejection_rate": n_tp_rejected / n_tp_total if n_tp_total else 0.0,
            "n_detections": n_detections,
            "fpr_by_category": point_fpr,
            "map50": point_map["map50"], "map5095": point_map["map"],
            "precision": point_map["precision"], "recall": point_map["recall"],
        },
        "bootstrap": bootstrap_result,
        "n_bootstrap": N_BOOTSTRAP, "seed": SEED,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2))
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()
