"""Generate a binary classification dataset (true firearm / false positive)
for the upcoming verification head, from the detections of the YOLOv8s
baseline (weapon-video-temporal/experiments/baseline_targeted_v1) on the
train + val splits of the targeted Ruiz-Santaquiteria dataset.

For each low-threshold detection (conf=0.10), a crop is extracted (20%
padding around the bbox) and labeled:
- max IoU with a GT bbox (any class) > 0.5 -> true_gun (1)
- otherwise -> false_positive (0)

Cross-project note: the baseline and the source dataset live in
weapon-video-temporal; this script (and the generated dataset) live in
weapon-detection-cross-domain, where the verification head will be developed
(src/rehead/). All source paths are therefore absolute.
"""
import csv
from pathlib import Path

from ultralytics import YOLO

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
VIDEO_TEMPORAL_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
WEIGHTS = VIDEO_TEMPORAL_ROOT / "experiments" / "baseline_targeted_v1" / "weights" / "best.pt"
TARGETED_DIR = VIDEO_TEMPORAL_ROOT / "datasets" / "processed_targeted"

REHEAD_ROOT = _cfg.CROSS_DOMAIN_ROOT
OUT_DATASET_DIR = REHEAD_ROOT / "datasets" / "rehead"
OUT_CSV = REHEAD_ROOT / "datasets" / "rehead" / "metadata.csv"

CONF_THRESHOLD = 0.10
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
    return (
        max(0, x1 - px),
        max(0, y1 - py),
        min(img_w, x2 + px),
        min(img_h, y2 + py),
    )


def main():
    from PIL import Image

    model = YOLO(str(WEIGHTS))

    for split in SPLITS:
        for label in ["true_gun", "false_positive"]:
            (OUT_DATASET_DIR / split / label).mkdir(parents=True, exist_ok=True)

    all_rows = []
    counts = {split: {"true_gun": 0, "false_positive": 0} for split in SPLITS}

    for split in SPLITS:
        img_dir = TARGETED_DIR / split / "images"
        lbl_dir = TARGETED_DIR / split / "labels"
        img_paths = sorted(img_dir.glob("*.jpg"))
        print(f"[{split}] {len(img_paths)} frames to process")

        for start in range(0, len(img_paths), BATCH_SIZE):
            batch = img_paths[start : start + BATCH_SIZE]
            results = model.predict(
                [str(p) for p in batch],
                conf=CONF_THRESHOLD,
                device=0,
                verbose=False,
                save=False,
            )

            for img_path, result in zip(batch, results):
                img_w, img_h = result.orig_shape[1], result.orig_shape[0]
                label_path = lbl_dir / (img_path.stem + ".txt")
                gt_boxes = load_gt(label_path, img_w, img_h)

                if len(result.boxes) == 0:
                    continue

                pil_img = None
                for det_idx, box in enumerate(result.boxes):
                    cls_id = int(box.cls.item())
                    conf = float(box.conf.item())
                    xyxy = tuple(box.xyxy[0].tolist())
                    gt_iou = best_iou(xyxy, gt_boxes)
                    label = "true_gun" if gt_iou > IOU_LABEL_THRESHOLD else "false_positive"

                    if pil_img is None:
                        pil_img = Image.open(img_path).convert("RGB")

                    px1, py1, px2, py2 = pad_and_clip(xyxy, img_w, img_h, PAD_FRAC)
                    if px2 - px1 < 2 or py2 - py1 < 2:
                        continue
                    crop = pil_img.crop((px1, py1, px2, py2))

                    crop_name = f"{img_path.stem}_det{det_idx}.jpg"
                    crop_path = OUT_DATASET_DIR / split / label / crop_name
                    crop.save(crop_path, quality=90)

                    counts[split][label] += 1
                    all_rows.append(
                        {
                            "crop_path": str(crop_path),
                            "source_frame": str(img_path),
                            "source_confidence": round(conf, 4),
                            "source_class": CLASS_NAMES.get(cls_id, str(cls_id)),
                            "ground_truth_iou": round(gt_iou, 4),
                            "label": 1 if label == "true_gun" else 0,
                            "split": split,
                            "crop_w": round(px2 - px1, 1),
                            "crop_h": round(py2 - py1, 1),
                        }
                    )

            done = min(start + BATCH_SIZE, len(img_paths))
            if (start // BATCH_SIZE) % 20 == 0 or done == len(img_paths):
                print(f"  [{split}] {done}/{len(img_paths)} frames processed, "
                      f"crops so far: true_gun={counts[split]['true_gun']} "
                      f"false_positive={counts[split]['false_positive']}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nTotal crops: {len(all_rows)}")
    for split in SPLITS:
        print(f"  {split}: true_gun={counts[split]['true_gun']} "
              f"false_positive={counts[split]['false_positive']}")
    print(f"Metadata CSV: {OUT_CSV}")


if __name__ == "__main__":
    main()
