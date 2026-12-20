"""Extraction élargie de faux positifs pour le classifier de re-vérification v3.

Le classifier v2 (weapon-detection-cross-domain/experiments/rehead_classifier_v2)
est limité par le faible volume de crops false_positive (330 train / 201 val,
extraits à conf=0.10). Ce script ré-infère le baseline à un seuil plus bas
(conf=0.05) sur les mêmes frames train+val du dataset ciblé (y compris les
frames background_pur, qui font déjà partie de train/val/images) et n'extrait
que les détections NOUVELLES par rapport au dataset v1 :
- conf >= 0.10 : déjà couvert par v1 (generate_rehead_dataset.py), ignoré ici
  pour éviter toute duplication.
- conf dans [0.05, 0.10) : zone non couverte par v1 -> nouveaux candidats.
  - IoU > 0.5 avec une bbox GT -> true_gun, déjà abondant côté v1, non
    sauvegardé ici (l'objectif est spécifiquement d'étendre le pool FP).
  - sinon -> false_positive, NOUVEAU, sauvegardé.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import csv
import random
from pathlib import Path

from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

PROJECT_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
WEIGHTS = PROJECT_ROOT / "experiments" / "baseline_targeted_v1" / "weights" / "best.pt"
TARGETED_DIR = PROJECT_ROOT / "datasets" / "processed_targeted"
MANIFEST_CATEGORIES = TARGETED_DIR / "selection_manifest.csv"

OUT_ROOT = PROJECT_ROOT / "datasets" / "rehead_extended"
OUT_CSV = OUT_ROOT / "metadata_new_fp.csv"

# Partie B : augmentations synthétiques (train uniquement, pas de val)
REHEAD_V1_ROOT = (_cfg.CROSS_DOMAIN_ROOT / "datasets/rehead")
AUGMENTED_DIR = OUT_ROOT / "train" / "false_positive_augmented"
AUGMENTATIONS_PER_SOURCE = 2  # 495 sources x2 = 990 -> pool total train x3.0
AUG_SEED = 42

CONF_LOW = 0.05
CONF_HIGH_ALREADY_COVERED = 0.10  # seuil utilisé par v1 (generate_rehead_dataset.py)
IOU_LABEL_THRESHOLD = 0.5
PAD_FRAC = 0.20
BATCH_SIZE = 32
CLASS_NAMES = {0: "Handgun", 1: "Machine_Gun"}
SPLITS = ["train", "val"]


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
            _, cx, cy, w, h = int(parts[0]), *(float(p) for p in parts[1:])
            boxes.append(yolo_to_xyxy(cx, cy, w, h, img_w, img_h))
    return boxes


def best_iou(box, gt_boxes):
    return max((iou(box, g) for g in gt_boxes), default=0.0)


def pad_and_clip(box, img_w, img_h, pad_frac):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    px, py = w * pad_frac, h * pad_frac
    return (max(0, x1 - px), max(0, y1 - py), min(img_w, x2 + px), min(img_h, y2 + py))


def load_categories():
    cats = {}
    with MANIFEST_CATEGORIES.open() as f:
        for row in csv.DictReader(f):
            cats[row["frame_path"]] = row["category"]
    return cats


def augment_false_positives():
    """Partie B : génère AUGMENTATIONS_PER_SOURCE copies augmentées par crop
    false_positive du pool train combiné (v1 + nouveaux extraits ci-dessus),
    dans datasets/rehead_extended/train/false_positive_augmented/. Val n'est
    volontairement pas augmenté (métriques d'évaluation doivent rester sur
    données réelles non synthétiques)."""
    random.seed(AUG_SEED)
    AUGMENTED_DIR.mkdir(parents=True, exist_ok=True)

    sources = sorted((REHEAD_V1_ROOT / "train" / "false_positive").glob("*.jpg"))
    sources += sorted((OUT_ROOT / "train" / "false_positive").glob("*.jpg"))
    print(f"\n[augment] {len(sources)} source false_positive crops (v1 + nouveaux) to augment")

    aug_tfm = transforms.Compose(
        [
            transforms.RandomRotation(degrees=10),
            transforms.RandomAffine(degrees=0, scale=(0.85, 1.15)),  # zoom +/-15%
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    )

    rows = []
    for src_path in sources:
        img = Image.open(src_path).convert("RGB")
        for k in range(AUGMENTATIONS_PER_SOURCE):
            aug_img = aug_tfm(img)
            out_name = f"{src_path.stem}_aug{k}.jpg"
            out_path = AUGMENTED_DIR / out_name
            aug_img.save(out_path, quality=90)
            rows.append(
                {
                    "crop_path": str(out_path),
                    "source_crop": str(src_path),
                    "label": 0,
                    "split": "train",
                    "augmentation": "rotation10_zoom15_colorjitter",
                }
            )

    aug_csv = OUT_ROOT / "metadata_augmented.csv"
    with aug_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[augment] {len(rows)} augmented crops written to {AUGMENTED_DIR}")
    print(f"[augment] Metadata: {aug_csv}")
    return len(sources), len(rows)


def main():
    for split in SPLITS:
        (OUT_ROOT / split / "false_positive").mkdir(parents=True, exist_ok=True)

    categories = load_categories()
    model = YOLO(str(WEIGHTS))

    all_rows = []
    counts = {split: {"new_fp": 0, "skipped_already_covered": 0, "skipped_true_gun": 0} for split in SPLITS}

    for split in SPLITS:
        img_dir = TARGETED_DIR / split / "images"
        lbl_dir = TARGETED_DIR / split / "labels"
        img_paths = sorted(img_dir.glob("*.jpg"))
        print(f"[{split}] {len(img_paths)} frames to process (conf={CONF_LOW})")

        for start in range(0, len(img_paths), BATCH_SIZE):
            batch = img_paths[start : start + BATCH_SIZE]
            results = model.predict(
                [str(p) for p in batch], conf=CONF_LOW, device=0, verbose=False, save=False
            )

            for img_path, result in zip(batch, results):
                if len(result.boxes) == 0:
                    continue
                img_w, img_h = result.orig_shape[1], result.orig_shape[0]
                label_path = lbl_dir / (img_path.stem + ".txt")
                gt_boxes = load_gt(label_path, img_w, img_h)
                frame_category = categories.get(str(img_path), "unknown")

                pil_img = None
                for det_idx, box in enumerate(result.boxes):
                    conf = float(box.conf.item())
                    if conf >= CONF_HIGH_ALREADY_COVERED:
                        counts[split]["skipped_already_covered"] += 1
                        continue  # déjà dans le dataset v1

                    cls_id = int(box.cls.item())
                    xyxy = tuple(box.xyxy[0].tolist())
                    gt_iou = best_iou(xyxy, gt_boxes)

                    if gt_iou > IOU_LABEL_THRESHOLD:
                        counts[split]["skipped_true_gun"] += 1
                        continue  # true_gun déjà abondant côté v1, pas dupliqué

                    if pil_img is None:
                        pil_img = Image.open(img_path).convert("RGB")

                    px1, py1, px2, py2 = pad_and_clip(xyxy, img_w, img_h, PAD_FRAC)
                    if px2 - px1 < 2 or py2 - py1 < 2:
                        continue
                    crop = pil_img.crop((px1, py1, px2, py2))
                    crop_name = f"{img_path.stem}_lowconf_det{det_idx}.jpg"
                    crop_path = OUT_ROOT / split / "false_positive" / crop_name
                    crop.save(crop_path, quality=90)

                    counts[split]["new_fp"] += 1
                    all_rows.append(
                        {
                            "crop_path": str(crop_path),
                            "source_frame": str(img_path),
                            "source_confidence": round(conf, 4),
                            "source_class": CLASS_NAMES.get(cls_id, str(cls_id)),
                            "ground_truth_iou": round(gt_iou, 4),
                            "label": 0,
                            "split": split,
                            "crop_w": round(px2 - px1, 1),
                            "crop_h": round(py2 - py1, 1),
                            "source_frame_category": frame_category,
                        }
                    )

            done = min(start + BATCH_SIZE, len(img_paths))
            if (start // BATCH_SIZE) % 20 == 0 or done == len(img_paths):
                print(
                    f"  [{split}] {done}/{len(img_paths)} frames, new_fp so far="
                    f"{counts[split]['new_fp']}"
                )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    if all_rows:
        with OUT_CSV.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    print(f"\nTotal new false_positive crops: {len(all_rows)}")
    for split in SPLITS:
        c = counts[split]
        print(
            f"  {split}: new_fp={c['new_fp']} "
            f"skipped(conf>=0.10, in v1)={c['skipped_already_covered']} "
            f"skipped(true_gun, not saved)={c['skipped_true_gun']}"
        )
    print(f"Metadata: {OUT_CSV}")

    n_sources, n_augmented = augment_false_positives()
    print(f"\nAugmentation: {n_sources} sources -> {n_augmented} augmented crops")


if __name__ == "__main__":
    main()
