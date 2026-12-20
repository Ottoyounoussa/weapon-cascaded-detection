"""Test cross-domain du pipeline complet (baseline Ruiz-Santaquiteria +
classifier de re-vérification Modèle B, seed=42, classifier retenu après
figeage) sur AI Weapons (256 photos de répliques airsoft/jouet, jamais
vues à l'entraînement ni du baseline ni du classifier). Aucune vraie arme
n'est attendue dans ce dataset : toute détection du baseline est par
construction un faux positif. Copie de test_pipeline_crossdomain.py
(Étape 5, exécuté avec v2) avec uniquement le classifier changé, pour
re-vérifier la généralisation cross-domain avec le classifier final.

Méthodologie identique à evaluate_full_pipeline.py : inférence baseline à
conf=0.05 (le seuil le plus bas requis pour les 3 lignes @0.25/@0.10/@0.05),
filtrage par seuil en post-traitement, classification de chaque détection
(crop + padding 20%, seuil de décision 0.50 sur P(false_positive)).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import csv
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO

VIDEO_TEMPORAL_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
CROSS_DOMAIN_ROOT = _cfg.CROSS_DOMAIN_ROOT

BASELINE_WEIGHTS = VIDEO_TEMPORAL_ROOT / "experiments" / "baseline_targeted_v1" / "weights" / "best.pt"
CLASSIFIER_WEIGHTS = CROSS_DOMAIN_ROOT / "experiments" / "rehead_ensemble" / "model_b" / "best.pt"

AI_WEAPONS_ROOT = _cfg.AI_WEAPONS_ROOT
AI_WEAPONS_IMAGES = AI_WEAPONS_ROOT / "images"
AI_WEAPONS_MANIFEST = AI_WEAPONS_ROOT / "MANIFEST.csv"

OUT_DIR = VIDEO_TEMPORAL_ROOT / "experiments"
OUT_PER_IMAGE_CSV = OUT_DIR / "crossdomain_ai_weapons_model_b_per_image.csv"
OUT_SUMMARY_JSON = OUT_DIR / "crossdomain_ai_weapons_model_b_summary.json"

CONF_INFERENCE = 0.05
THRESHOLDS = [0.25, 0.10, 0.05]
CLASSIFIER_DECISION_THRESHOLD = 0.50
PAD_FRAC = 0.20
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAMES = {0: "Handgun", 1: "Machine_Gun"}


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
    if not crops:
        return []
    batch = torch.stack([clf_tfm(c) for c in crops]).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(classifier(batch), dim=1)
    return probs[:, 0].cpu().tolist()


def main():
    manifest = {}
    with AI_WEAPONS_MANIFEST.open() as f:
        for row in csv.DictReader(f):
            manifest[row["image_filename"]] = row["ai_weapons_class"]

    yolo_model = YOLO(str(BASELINE_WEIGHTS))
    classifier = load_classifier()

    img_paths = sorted(AI_WEAPONS_IMAGES.glob("*.jpg"))
    print(f"AI Weapons images: {len(img_paths)}")

    per_image_records = []
    total_baseline_dets = 0
    total_pipeline_dets = 0

    for start in range(0, len(img_paths), BATCH_SIZE):
        batch_paths = img_paths[start : start + BATCH_SIZE]
        results = yolo_model.predict(
            [str(p) for p in batch_paths], conf=CONF_INFERENCE, device=0, verbose=False, save=False
        )

        for img_path, result in zip(batch_paths, results):
            img_w, img_h = result.orig_shape[1], result.orig_shape[0]
            ai_class = manifest.get(img_path.name, "unknown")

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

            total_baseline_dets += len(dets)
            n_pipeline_kept = sum(
                1 for i in range(len(dets)) if prob_fp_by_det.get(i, 1.0) < CLASSIFIER_DECISION_THRESHOLD
            )
            total_pipeline_dets += n_pipeline_kept

            record = {"image": img_path.name, "ai_weapons_class": ai_class}
            for thr in THRESHOLDS:
                baseline_hit = any(cf >= thr for _, _, cf in dets)
                pipeline_hit = any(
                    cf >= thr and prob_fp_by_det.get(i, 1.0) < CLASSIFIER_DECISION_THRESHOLD
                    for i, (_, _, cf) in enumerate(dets)
                )
                record[f"baseline_hit@{thr}"] = baseline_hit
                record[f"pipeline_hit@{thr}"] = pipeline_hit
            per_image_records.append(record)

        done = min(start + BATCH_SIZE, len(img_paths))
        print(f"  {done}/{len(img_paths)} images processed")

    fieldnames = list(per_image_records[0].keys())
    with OUT_PER_IMAGE_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_image_records)
    print(f"Per-image results: {OUT_PER_IMAGE_CSV}")

    print("\n=== FP-R global : baseline vs pipeline ===")
    summary = {"global": {}, "by_class": {}}
    n_total = len(per_image_records)
    for thr in THRESHOLDS:
        b_fpr = sum(1 for r in per_image_records if r[f"baseline_hit@{thr}"]) / n_total
        p_fpr = sum(1 for r in per_image_records if r[f"pipeline_hit@{thr}"]) / n_total
        summary["global"][str(thr)] = {"baseline_fpr": b_fpr, "pipeline_fpr": p_fpr, "n": n_total}
        print(f"@{thr}: baseline={b_fpr:.4f} pipeline={p_fpr:.4f}")

    print("\n=== FP-R par type de réplique ===")
    for ai_class in ["Airsoft Gun", "Toy Gun"]:
        class_records = [r for r in per_image_records if r["ai_weapons_class"] == ai_class]
        n = len(class_records)
        summary["by_class"][ai_class] = {"n": n}
        for thr in THRESHOLDS:
            b_fpr = sum(1 for r in class_records if r[f"baseline_hit@{thr}"]) / n if n else 0.0
            p_fpr = sum(1 for r in class_records if r[f"pipeline_hit@{thr}"]) / n if n else 0.0
            summary["by_class"][ai_class][str(thr)] = {"baseline_fpr": b_fpr, "pipeline_fpr": p_fpr}
        print(f"{ai_class} (n={n}):")
        for thr in THRESHOLDS:
            s = summary["by_class"][ai_class][str(thr)]
            print(f"  @{thr}: baseline={s['baseline_fpr']:.4f} pipeline={s['pipeline_fpr']:.4f}")

    summary["total_baseline_detections"] = total_baseline_dets
    summary["total_pipeline_detections"] = total_pipeline_dets
    summary["n_filtered_by_classifier"] = total_baseline_dets - total_pipeline_dets

    import json

    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nSummary: {OUT_SUMMARY_JSON}")
    print(f"Total detections: baseline={total_baseline_dets} pipeline={total_pipeline_dets} "
          f"filtered={total_baseline_dets - total_pipeline_dets}")


if __name__ == "__main__":
    main()
