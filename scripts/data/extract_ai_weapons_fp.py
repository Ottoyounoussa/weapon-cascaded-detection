"""Extract REAL false positives from AI Weapons (256 photos of airsoft/toy
replicas, cross-domain, never seen during training) to enrich the
verification dataset with non-synthetic FPs.

Every baseline detection on AI Weapons is a false positive by construction
(no true firearm in this dataset). Writes only to datasets/rehead_v4/ —
datasets/rehead/ (v1/v2) is left untouched.
"""
import csv
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
BASELINE_WEIGHTS = _cfg.DETECTOR_WEIGHTS
AI_WEAPONS_ROOT = _cfg.AI_WEAPONS_ROOT
AI_WEAPONS_IMAGES = AI_WEAPONS_ROOT / "images"
AI_WEAPONS_MANIFEST = AI_WEAPONS_ROOT / "MANIFEST.csv"

OUT_DIR = _cfg.CROSS_DOMAIN_ROOT / "datasets" / "rehead_v4"
OUT_CROPS_DIR = OUT_DIR / "train" / "false_positive_ai_weapons"
OUT_CSV = OUT_DIR / "metadata_ai_weapons_fp.csv"

CONF_THRESHOLD = 0.10
PAD_FRAC = 0.20
BATCH_SIZE = 32
CLASS_NAMES = {0: "Handgun", 1: "Machine_Gun"}


def pad_and_clip(box, img_w, img_h, pad_frac):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    px, py = w * pad_frac, h * pad_frac
    return (max(0, x1 - px), max(0, y1 - py), min(img_w, x2 + px), min(img_h, y2 + py))


def main():
    OUT_CROPS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = {}
    with AI_WEAPONS_MANIFEST.open() as f:
        for row in csv.DictReader(f):
            manifest[row["image_filename"]] = row["ai_weapons_class"]

    model = YOLO(str(BASELINE_WEIGHTS))
    img_paths = sorted(AI_WEAPONS_IMAGES.glob("*.jpg"))
    print(f"AI Weapons images: {len(img_paths)}, conf={CONF_THRESHOLD}")

    rows = []
    for start in range(0, len(img_paths), BATCH_SIZE):
        batch = img_paths[start : start + BATCH_SIZE]
        results = model.predict(
            [str(p) for p in batch], conf=CONF_THRESHOLD, device=0, verbose=False, save=False
        )

        for img_path, result in zip(batch, results):
            if len(result.boxes) == 0:
                continue
            img_w, img_h = result.orig_shape[1], result.orig_shape[0]
            ai_class = manifest.get(img_path.name, "unknown")
            pil_img = None

            for det_idx, box in enumerate(result.boxes):
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                xyxy = tuple(box.xyxy[0].tolist())

                px1, py1, px2, py2 = pad_and_clip(xyxy, img_w, img_h, PAD_FRAC)
                if px2 - px1 < 2 or py2 - py1 < 2:
                    continue
                if pil_img is None:
                    pil_img = Image.open(img_path).convert("RGB")
                crop = pil_img.crop((px1, py1, px2, py2))

                crop_name = f"{img_path.stem}_det{det_idx}.jpg"
                crop_path = OUT_CROPS_DIR / crop_name
                crop.save(crop_path, quality=90)

                rows.append(
                    {
                        "crop_path": str(crop_path),
                        "source_frame": str(img_path),
                        "source_confidence": round(conf, 4),
                        "source_class": CLASS_NAMES.get(cls_id, str(cls_id)),
                        "label": 0,
                        "split": "train",
                        "ai_weapons_class": ai_class,
                        "crop_w": round(px2 - px1, 1),
                        "crop_h": round(py2 - py1, 1),
                    }
                )

        done = min(start + BATCH_SIZE, len(img_paths))
        print(f"  {done}/{len(img_paths)} images processed, FP so far: {len(rows)}")

    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    print(f"\nTotal AI Weapons FP extracted: {len(rows)}")
    from collections import Counter

    by_class = Counter(r["ai_weapons_class"] for r in rows)
    print(f"By type: {dict(by_class)}")
    confs = [r["source_confidence"] for r in rows]
    if confs:
        print(f"Confidence: min={min(confs):.3f} max={max(confs):.3f} mean={sum(confs)/len(confs):.3f}")
    print(f"Metadata: {OUT_CSV}")


if __name__ == "__main__":
    main()
