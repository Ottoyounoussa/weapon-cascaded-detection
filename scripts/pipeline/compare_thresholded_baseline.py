"""Single inference pass on the in-domain test set (2,358 frames) that produces
the raw per-frame cache used by every downstream in-domain evaluation:

    <VIDEO_TEMPORAL_ROOT>/experiments/pipeline_raw_cache.json

For each frame the cache stores the category, the ground-truth boxes and every
detector output above a confidence floor of 0.05, together with the Model B
classifier probability P(false_positive) for that detection. All pipeline
configurations (CONFIG-A, CONFIG-B, CONFIG-C, CONFIG-A-Conservative) and all
thresholded baselines are derived from this single cache without any further
GPU pass (see scripts/eval/definitive_pipeline_evaluation.py,
scripts/eval/definitive_comparison_q2.py,
scripts/eval/evaluate_conservative_pipeline.py and
scripts/figures/render_pareto_v2.py).

Note on the secondary outputs. After writing the cache, this script also
writes a preliminary comparison (CONCURRENT_BASELINE_COMPARISON.md,
concurrent_baseline_summary.json, tradeoff_curve.png) in which "pipeline"
denotes an entry threshold of 0.10 followed by Model B at 0.50, i.e. CONFIG-B.
That preliminary comparison is NOT the one reported in the manuscript: the
paper's CONFIG-A uses an entry threshold of 0.25, and the definitive
comparison is produced by scripts/eval/definitive_comparison_q2.py. It is kept
here unchanged for traceability (see REPRODUCIBILITY.md, section 7).

The published copy of the cache is results/in_domain/pipeline_raw_cache.json
(MD5 4ca00748272cd251a57e12b0ad4bada9).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou

VIDEO_TEMPORAL_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
CROSS_DOMAIN_ROOT = _cfg.CROSS_DOMAIN_ROOT

BASELINE_WEIGHTS = VIDEO_TEMPORAL_ROOT / "experiments" / "baseline_targeted_v1" / "weights" / "best.pt"
CLASSIFIER_WEIGHTS = CROSS_DOMAIN_ROOT / "experiments" / "rehead_ensemble" / "model_b" / "best.pt"
TEST_IMAGES = VIDEO_TEMPORAL_ROOT / "datasets" / "processed_targeted" / "test" / "images"
TEST_LABELS = VIDEO_TEMPORAL_ROOT / "datasets" / "processed_targeted" / "test" / "labels"
MANIFEST_CATEGORIES = VIDEO_TEMPORAL_ROOT / "datasets" / "processed_targeted" / "selection_manifest.csv"

OUT_DIR = VIDEO_TEMPORAL_ROOT / "experiments"
CACHE_JSON = OUT_DIR / "pipeline_raw_cache.json"
OUT_MD = VIDEO_TEMPORAL_ROOT / "docs" / "CONCURRENT_BASELINE_COMPARISON.md"
OUT_FIG = VIDEO_TEMPORAL_ROOT / "figures" / "tradeoff_curve.png"

CONF_FLOOR = 0.05
PIPELINE_BASELINE_THRESHOLD = 0.10
CLASSIFIER_DECISION_THRESHOLD = 0.50
IOU_MATCH = 0.5
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAMES = {0: "Handgun", 1: "Machine_Gun"}
CATEGORIES = ["confusion_sans_arme", "confusion_pure", "armes_propres", "background_pur"]
IOU_THRESHOLDS_MAP = np.linspace(0.5, 0.95, 10)


def yolo_to_xyxy(cx, cy, w, h, img_w, img_h):
    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h
    return x1, y1, x2, y2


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


def load_gt(label_path, img_w, img_h):
    boxes = []
    if label_path.exists() and label_path.stat().st_size > 0:
        for line in label_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cls_id, cx, cy, w, h = int(parts[0]), *(float(p) for p in parts[1:])
            boxes.append((cls_id, yolo_to_xyxy(cx, cy, w, h, img_w, img_h)))
    return boxes


def pad_and_clip(box, img_w, img_h, pad_frac=0.20):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    px, py = w * pad_frac, h * pad_frac
    return (max(0, x1 - px), max(0, y1 - py), min(img_w, x2 + px), min(img_h, y2 + py))


def load_classifier():
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, 2))
    model.load_state_dict(torch.load(CLASSIFIER_WEIGHTS, map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()
    return model


clf_tfm = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def classify_crops(classifier, crops):
    if not crops:
        return []
    batch = torch.stack([clf_tfm(c) for c in crops]).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(classifier(batch), dim=1)
    return probs[:, 0].cpu().tolist()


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
        if best_iou >= IOU_MATCH:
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
    target_cls = np.array([t[1] for t in all_targets])
    used_matrix = {
        img_idx: np.zeros((len(v), len(IOU_THRESHOLDS_MAP)), dtype=bool)
        for img_idx, v in by_image_gt.items()
    }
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
            valid = ious >= thr
            valid = valid & (~used_matrix[img_idx][:, t_idx])
            if valid.any():
                j = int(np.argmax(np.where(valid, ious, -1)))
                used_matrix[img_idx][j, t_idx] = True
                tp[i, t_idx] = True
    results = ap_per_class(tp, conf, pred_cls, target_cls, names=CLASS_NAMES)
    tp_c, fp_c, p_c, r_c, f1_c, ap_c, unique_classes = results[:7]
    map50 = ap_c[:, 0].mean() if len(ap_c) else 0.0
    map5095 = ap_c.mean() if len(ap_c) else 0.0
    return {
        "map50": float(map50), "map": float(map5095),
        "precision": float(p_c.mean()) if len(p_c) else 0.0,
        "recall": float(r_c.mean()) if len(r_c) else 0.0,
    }


def main():
    categories = {}
    with MANIFEST_CATEGORIES.open() as f:
        for row in csv.DictReader(f):
            categories[Path(row["frame_path"]).name] = row["category"]

    yolo_model = YOLO(str(BASELINE_WEIGHTS))
    classifier = load_classifier()

    img_paths = sorted(TEST_IMAGES.glob("*.jpg"))
    print(f"Test frames: {len(img_paths)}")

    per_frame_cache = []

    for start in range(0, len(img_paths), BATCH_SIZE):
        batch_paths = img_paths[start : start + BATCH_SIZE]
        results = yolo_model.predict(
            [str(p) for p in batch_paths], conf=CONF_FLOOR, device=0, verbose=False, save=False
        )
        for img_path, result in zip(batch_paths, results):
            img_w, img_h = result.orig_shape[1], result.orig_shape[0]
            label_path = TEST_LABELS / (img_path.stem + ".txt")
            gt_boxes = load_gt(label_path, img_w, img_h)
            category = categories.get(img_path.name, "unknown")

            dets = []
            for box in result.boxes:
                cls_id = int(box.cls.item())
                conf_ = float(box.conf.item())
                xyxy = tuple(box.xyxy[0].tolist())
                dets.append((cls_id, xyxy, conf_))

            crops, crop_idx = [], []
            pil_img = None
            for i, (cls_id, xyxy, conf_) in enumerate(dets):
                px1, py1, px2, py2 = pad_and_clip(xyxy, img_w, img_h)
                if px2 - px1 < 2 or py2 - py1 < 2:
                    continue
                if pil_img is None:
                    pil_img = Image.open(img_path).convert("RGB")
                crops.append(pil_img.crop((px1, py1, px2, py2)))
                crop_idx.append(i)
            probs_fp = classify_crops(classifier, crops)
            prob_fp_by_det = {crop_idx[k]: probs_fp[k] for k in range(len(crop_idx))}

            per_frame_cache.append({
                "frame": img_path.name,
                "category": category,
                "gt": [[c, list(b)] for c, b in gt_boxes],
                "dets": [[c, list(b), cf, prob_fp_by_det.get(i, 1.0)] for i, (c, b, cf) in enumerate(dets)],
            })
        if (start // BATCH_SIZE) % 10 == 0:
            print(f"  {min(start+BATCH_SIZE, len(img_paths))}/{len(img_paths)}")

    CACHE_JSON.write_text(json.dumps(per_frame_cache))
    print(f"Cache saved: {CACHE_JSON}")

    # Build configs
    configs = {
        "baseline@0.25": lambda d: d[2] >= 0.25,
        "baseline@0.50": lambda d: d[2] >= 0.50,
        "baseline@0.75": lambda d: d[2] >= 0.75,
        "pipeline (baseline@0.10 + ModelB@0.50)": lambda d: d[2] >= PIPELINE_BASELINE_THRESHOLD and d[3] < CLASSIFIER_DECISION_THRESHOLD,
    }

    results_summary = {}
    for cfg_name, keep_fn in configs.items():
        by_cat = {cat: {"n_frames": 0, "n_with_fp": 0} for cat in CATEGORIES}
        all_preds, all_targets = [], []
        for img_idx, frame in enumerate(per_frame_cache):
            cat = frame["category"]
            gt_boxes = [(c, tuple(b)) for c, b in frame["gt"]]
            for c, b in gt_boxes:
                all_targets.append((img_idx, c, b))
            kept_dets = [(c, tuple(b), cf) for c, b, cf, pfp in frame["dets"] if keep_fn((c, b, cf, pfp))]
            for c, b, cf in kept_dets:
                all_preds.append((img_idx, c, b, cf))
            if cat in by_cat:
                by_cat[cat]["n_frames"] += 1
                n_fp = match_and_count_fp(kept_dets, gt_boxes)
                if n_fp > 0:
                    by_cat[cat]["n_with_fp"] += 1

        fpr_by_cat = {cat: (v["n_with_fp"] / v["n_frames"] if v["n_frames"] else 0.0) for cat, v in by_cat.items()}
        map_metrics = compute_map(all_preds, all_targets)
        results_summary[cfg_name] = {"fpr_by_category": fpr_by_cat, **map_metrics, "n_detections": len(all_preds)}
        print(f"{cfg_name}: {results_summary[cfg_name]}")

    # Report
    lines = ["# Comparison with the thresholded baseline (preliminary, CONFIG-B)\n"]
    lines.append("## Compared configurations\n")
    lines.append("- `baseline@0.25/0.50/0.75`: detector alone, final output filtered at this confidence threshold, no classifier.")
    lines.append("- `pipeline`: detector run at conf>=0.10, then filtered by Model B (decision threshold 0.50 on P(false_positive)); this is CONFIG-B, not the CONFIG-A reported in the paper.\n")
    lines.append("## FP-R by category\n")
    lines.append("| Category | " + " | ".join(configs.keys()) + " |")
    lines.append("|---|" + "---|" * len(configs))
    for cat in CATEGORIES:
        row = [f"{results_summary[cfg]['fpr_by_category'][cat]*100:.2f}%" for cfg in configs]
        lines.append(f"| {cat} | " + " | ".join(row) + " |")
    lines.append("\n## Global metrics\n")
    lines.append("| Config | mAP50 | mAP50-95 | Precision | Recall | Total detections |")
    lines.append("|---|---|---|---|---|---|")
    for cfg in configs:
        r = results_summary[cfg]
        lines.append(f"| {cfg} | {r['map50']:.4f} | {r['map']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['n_detections']} |")

    OUT_MD.write_text("\n".join(lines))
    print(f"Report: {OUT_MD}")

    # Trade-off curve: mean FP-R (4 categories) vs recall, for each configuration
    fig, ax = plt.subplots(figsize=(7.5, 6))
    markers = {"baseline@0.25": "o", "baseline@0.50": "s", "baseline@0.75": "^",
               "pipeline (baseline@0.10 + ModelB@0.50)": "*"}
    colors = {"baseline@0.25": "#888888", "baseline@0.50": "#4C72B0", "baseline@0.75": "#C44E52",
              "pipeline (baseline@0.10 + ModelB@0.50)": "#DD8452"}
    for cfg in configs:
        r = results_summary[cfg]
        mean_fpr = np.mean(list(r["fpr_by_category"].values())) * 100
        ax.scatter(r["recall"], mean_fpr, s=180, marker=markers[cfg], color=colors[cfg], label=cfg, edgecolor="black", linewidth=1)
    ax.set_xlabel("Global recall")
    ax.set_ylabel("Mean FP-R (4 categories, %)")
    ax.set_title("FP-R vs recall trade-off: pipeline (CONFIG-B) vs thresholded baseline")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure: {OUT_FIG}")

    dominance = {}
    for cfg in ["baseline@0.50", "baseline@0.75"]:
        r_cfg = results_summary[cfg]
        r_pipe = results_summary["pipeline (baseline@0.10 + ModelB@0.50)"]
        mean_fpr_cfg = np.mean(list(r_cfg["fpr_by_category"].values()))
        mean_fpr_pipe = np.mean(list(r_pipe["fpr_by_category"].values()))
        dominance[cfg] = {
            "pipeline_better_fpr": bool(mean_fpr_pipe < mean_fpr_cfg),
            "pipeline_better_recall": bool(r_pipe["recall"] > r_cfg["recall"]),
            "pipeline_dominates": bool(mean_fpr_pipe < mean_fpr_cfg and r_pipe["recall"] > r_cfg["recall"]),
        }
    print(json.dumps(dominance, indent=2))
    (OUT_DIR / "concurrent_baseline_summary.json").write_text(json.dumps({"results": results_summary, "dominance": dominance}, indent=2))


if __name__ == "__main__":
    main()
