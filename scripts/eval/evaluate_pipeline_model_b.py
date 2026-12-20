"""Évaluation du pipeline complet (baseline YOLOv8s + classifier de
re-vérification Modèle B, seed=42, issu de l'ensemble de l'Étape 8) sur le
split test du dataset ciblé. Modèle B a été identifié comme le meilleur
classifier individuel sur recall FP isolé (0.612 vs 0.552 pour v2) — ce
script vérifie si cet avantage se traduit au niveau du pipeline complet.
Copie de evaluate_full_pipeline.py (Étape 4) avec une seule modification :
CLASSIFIER_WEIGHTS pointe vers rehead_ensemble/model_b/best.pt au lieu de
rehead_classifier_v2/best.pt. Sorties distinctes pour ne pas écraser les
résultats v2 (full_pipeline_summary.json reste intact).

Méthodologie :
- Le baseline est inféré une seule fois à conf=0.05 (le seuil le plus bas des
  3 requis pour l'analyse stratifiée @0.25/@0.10/@0.05) : conf=0.10 seul
  empêcherait de calculer la ligne "@0.05" demandée en Partie B, donc on
  infère large puis on filtre par seuil en post-traitement pour les 3 lignes,
  exactement comme dans evaluate_fpr_stratified.py (méthodologie identique
  pour rester comparable).
- Chaque détection (quel que soit son seuil final) est passée au classifier
  v2 (crop + padding 20%, seuil de décision 0.50 sur P(false_positive), le
  seuil optimal identifié en Étape 2bis). Une détection est retenue par le
  pipeline si le classifier prédit true_gun.
- FP-R stratifié : réutilise la logique de evaluate_fpr_stratified.py (IoU
  >= 0.5, même classe, appariement glouton par confiance décroissante).
- mAP50 / mAP50-95 : calculées manuellement via ultralytics.utils.metrics
  (box_iou + ap_per_class), sur 10 seuils IoU (0.50:0.05:0.95) pour rester
  cohérent avec la méthodologie mAP standard COCO/Ultralytics, appliquée à
  l'ensemble de prédictions du baseline (non filtré) vs du pipeline (filtré
  par le classifier).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import csv
import json
from collections import defaultdict
from pathlib import Path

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
TARGETED_TEST_IMAGES = VIDEO_TEMPORAL_ROOT / "datasets" / "processed_targeted" / "test" / "images"
TARGETED_TEST_LABELS = VIDEO_TEMPORAL_ROOT / "datasets" / "processed_targeted" / "test" / "labels"
MANIFEST_CATEGORIES = VIDEO_TEMPORAL_ROOT / "datasets" / "processed_targeted" / "selection_manifest.csv"

OUT_DIR = VIDEO_TEMPORAL_ROOT / "experiments"
OUT_PER_FRAME_CSV = OUT_DIR / "pipeline_model_b_per_frame.csv"
OUT_SUMMARY_JSON = OUT_DIR / "pipeline_model_b_summary.json"

CONF_INFERENCE = 0.05  # seuil bas d'inférence baseline, filtré ensuite par seuil
THRESHOLDS = [0.25, 0.10, 0.05]
IOU_MATCH = 0.5
CLASSIFIER_DECISION_THRESHOLD = 0.50  # P(false_positive) >= 0.50 -> filtré
PAD_FRAC = 0.20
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


def load_gt(label_path: Path, img_w: int, img_h: int):
    boxes = []
    if label_path.exists() and label_path.stat().st_size > 0:
        for line in label_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cls_id, cx, cy, w, h = int(parts[0]), *(float(p) for p in parts[1:])
            boxes.append((cls_id, yolo_to_xyxy(cx, cy, w, h, img_w, img_h)))
    return boxes


def pad_and_clip(box, img_w, img_h, pad_frac):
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
    """crops: list of PIL images. Returns list of P(false_positive)."""
    if not crops:
        return []
    batch = torch.stack([clf_tfm(c) for c in crops]).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(classifier(batch), dim=1)
    return probs[:, 0].cpu().tolist()  # index 0 = false_positive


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
    """all_preds: list of (img_idx, cls_id, xyxy, conf). all_targets: list of (img_idx, cls_id, xyxy).
    Returns dict with map50, map, precision, recall (macro over classes, at max-F1 threshold)."""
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
        ious = box_iou(pred_box_t, gt_boxes_t).numpy()[0]  # shape [n_gt]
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
        "map50": float(map50),
        "map": float(map5095),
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

    img_paths = sorted(TARGETED_TEST_IMAGES.glob("*.jpg"))
    print(f"Test frames: {len(img_paths)}")

    per_frame_records = []
    all_baseline_preds, all_pipeline_preds, all_targets = [], [], []

    for start in range(0, len(img_paths), BATCH_SIZE):
        batch_paths = img_paths[start : start + BATCH_SIZE]
        results = yolo_model.predict(
            [str(p) for p in batch_paths], conf=CONF_INFERENCE, device=0, verbose=False, save=False
        )

        for img_idx_offset, (img_path, result) in enumerate(zip(batch_paths, results)):
            img_idx = start + img_idx_offset
            img_w, img_h = result.orig_shape[1], result.orig_shape[0]
            label_path = TARGETED_TEST_LABELS / (img_path.stem + ".txt")
            gt_boxes = load_gt(label_path, img_w, img_h)
            for cls_id, box in gt_boxes:
                all_targets.append((img_idx, cls_id, box))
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
                px1, py1, px2, py2 = pad_and_clip(xyxy, img_w, img_h, PAD_FRAC)
                if px2 - px1 < 2 or py2 - py1 < 2:
                    continue
                if pil_img is None:
                    pil_img = Image.open(img_path).convert("RGB")
                crops.append(pil_img.crop((px1, py1, px2, py2)))
                crop_idx.append(i)

            probs_fp = classify_crops(classifier, crops)
            prob_fp_by_det = {crop_idx[k]: probs_fp[k] for k in range(len(crop_idx))}

            record = {"frame": img_path.name, "category": category}
            for thr in THRESHOLDS:
                baseline_preds_thr = [(c, b, cf) for c, b, cf in dets if cf >= thr]
                pipeline_preds_thr = [
                    (c, b, cf)
                    for i, (c, b, cf) in enumerate(dets)
                    if cf >= thr and prob_fp_by_det.get(i, 1.0) < CLASSIFIER_DECISION_THRESHOLD
                ]
                record[f"baseline_fp@{thr}"] = match_and_count_fp(baseline_preds_thr, gt_boxes)
                record[f"pipeline_fp@{thr}"] = match_and_count_fp(pipeline_preds_thr, gt_boxes)

            per_frame_records.append(record)

            for i, (cls_id, xyxy, conf_) in enumerate(dets):
                all_baseline_preds.append((img_idx, cls_id, xyxy, conf_))
                if prob_fp_by_det.get(i, 1.0) < CLASSIFIER_DECISION_THRESHOLD:
                    all_pipeline_preds.append((img_idx, cls_id, xyxy, conf_))

        done = min(start + BATCH_SIZE, len(img_paths))
        if (start // BATCH_SIZE) % 10 == 0 or done == len(img_paths):
            print(f"  {done}/{len(img_paths)} frames processed")

    fieldnames = list(per_frame_records[0].keys())
    with OUT_PER_FRAME_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_frame_records)
    print(f"Per-frame results: {OUT_PER_FRAME_CSV}")

    print("\n=== FP-R stratifié : baseline vs pipeline ===")
    summary = {"categories": {}, "map": {}}
    for cat in CATEGORIES:
        cat_records = [r for r in per_frame_records if r["category"] == cat]
        n = len(cat_records)
        summary["categories"][cat] = {"n_frames": n}
        for thr in THRESHOLDS:
            b_fpr = sum(1 for r in cat_records if r[f"baseline_fp@{thr}"] > 0) / n if n else 0.0
            p_fpr = sum(1 for r in cat_records if r[f"pipeline_fp@{thr}"] > 0) / n if n else 0.0
            summary["categories"][cat][str(thr)] = {"baseline_fpr": b_fpr, "pipeline_fpr": p_fpr}
        print(f"{cat} (n={n}):")
        for thr in THRESHOLDS:
            s = summary["categories"][cat][str(thr)]
            print(f"  @{thr}: baseline={s['baseline_fpr']:.4f} pipeline={s['pipeline_fpr']:.4f}")

    print("\n=== mAP : baseline vs pipeline ===")
    baseline_map = compute_map(all_baseline_preds, all_targets)
    pipeline_map = compute_map(all_pipeline_preds, all_targets)
    summary["map"]["baseline"] = baseline_map
    summary["map"]["pipeline"] = pipeline_map
    print("baseline:", baseline_map)
    print("pipeline:", pipeline_map)

    summary["n_baseline_detections_total"] = len(all_baseline_preds)
    summary["n_pipeline_detections_total"] = len(all_pipeline_preds)
    summary["n_filtered_by_classifier"] = len(all_baseline_preds) - len(all_pipeline_preds)

    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nSummary: {OUT_SUMMARY_JSON}")


if __name__ == "__main__":
    main()
