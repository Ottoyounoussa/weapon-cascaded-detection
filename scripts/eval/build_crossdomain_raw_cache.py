"""Construit un cache brut par-detection pour AI Weapons (256 images),
analogue a experiments/pipeline_raw_cache.json pour le test set in-domain :
detections baseline (conf=0.05 floor) + probabilite classifier Model B par
detection. Necessaire pour evaluer CONFIG-A-CONSERVATIVE (regle asymetrique
avec bypass a conf>=0.75), qui ne peut pas etre derivee des seuls flags
pipeline_hit@thr agreges deja sauvegardes par
test_pipeline_crossdomain_model_b.py.

Une seule passe d'inference (baseline + classifier), pas de retrain.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import csv
import json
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

OUT_CACHE = VIDEO_TEMPORAL_ROOT / "experiments" / "crossdomain_raw_cache.json"

CONF_FLOOR = 0.05
PAD_FRAC = 0.20
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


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


def main():
    manifest = {}
    with AI_WEAPONS_MANIFEST.open() as f:
        for row in csv.DictReader(f):
            manifest[row["image_filename"]] = row["ai_weapons_class"]

    yolo_model = YOLO(str(BASELINE_WEIGHTS))
    classifier = load_classifier()

    img_paths = sorted(AI_WEAPONS_IMAGES.glob("*.jpg"))
    print(f"AI Weapons images: {len(img_paths)}")

    cache = []
    for start in range(0, len(img_paths), BATCH_SIZE):
        batch_paths = img_paths[start : start + BATCH_SIZE]
        results = yolo_model.predict(
            [str(p) for p in batch_paths], conf=CONF_FLOOR, device=0, verbose=False, save=False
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
                px1, py1, px2, py2 = pad_and_clip(xyxy, img_w, img_h)
                if px2 - px1 < 2 or py2 - py1 < 2:
                    continue
                if pil_img is None:
                    pil_img = Image.open(img_path).convert("RGB")
                crops.append(pil_img.crop((px1, py1, px2, py2)))
                crop_idx.append(i)
            probs_fp = classify_crops(classifier, crops)
            prob_fp_by_det = {crop_idx[k]: probs_fp[k] for k in range(len(crop_idx))}

            cache.append({
                "image": img_path.name,
                "ai_weapons_class": ai_class,
                "dets": [[c, list(b), cf, prob_fp_by_det.get(i, 1.0)] for i, (c, b, cf) in enumerate(dets)],
            })
        print(f"  {min(start+BATCH_SIZE, len(img_paths))}/{len(img_paths)}")

    OUT_CACHE.write_text(json.dumps(cache))
    print(f"Saved: {OUT_CACHE}")


if __name__ == "__main__":
    main()
