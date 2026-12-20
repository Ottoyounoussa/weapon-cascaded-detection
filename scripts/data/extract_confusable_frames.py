"""Run vanilla COCO-pretrained YOLOv8s over every frame of the Ruiz-Santaquiteria
processed split (train/val/test) at a low confidence threshold, and record which
frames trigger detections of COCO classes that are visually confusable with a
handheld firearm (cell phone, remote, backpack, baseball bat, book, handbag).

Output: a CSV with one row per frame, used downstream to build a targeted
dataset enriched in these hard/confusable cases.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import csv
from pathlib import Path

from ultralytics import YOLO

PROCESSED_DIR = (_cfg.VIDEO_TEMPORAL_ROOT / "datasets/processed")
WEIGHTS = str(_cfg.COCO_YOLOV8S_WEIGHTS)
CONF_THRESHOLD = 0.15
BATCH_SIZE = 32
OUT_CSV = (_cfg.VIDEO_TEMPORAL_ROOT / "experiments/confusable_frames_inference.csv")

# COCO class ids we care about (visually confusable handheld objects)
CONFUSABLE_IDS = {
    67: "cell phone",
    65: "remote",
    24: "backpack",
    34: "baseball bat",
    73: "book",
    26: "handbag",
}

SPLITS = ["train", "val", "test"]


def gt_info(label_path: Path):
    """Return (has_gun_gt: bool, gun_annotated: str) for a YOLO label file."""
    if not label_path.exists() or label_path.stat().st_size == 0:
        return False, ""
    class_ids = set()
    for line in label_path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        class_ids.add(int(parts[0]))
    if not class_ids:
        return False, ""
    names = {0: "Handgun", 1: "Machine_Gun"}
    return True, ",".join(sorted(names.get(c, str(c)) for c in class_ids))


def main():
    model = YOLO(WEIGHTS)

    all_frames = []
    for split in SPLITS:
        img_dir = PROCESSED_DIR / split / "images"
        for img_path in sorted(img_dir.glob("*.jpg")):
            all_frames.append((split, img_path))

    print(f"Total frames to process: {len(all_frames)}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "frame_path",
                "split",
                "has_gun_gt",
                "coco_detections_names",
                "coco_confidences",
                "gun_annotated",
            ]
        )

        processed = 0
        paths = [str(p) for _, p in all_frames]
        meta = [(split, p) for split, p in all_frames]

        for start in range(0, len(paths), BATCH_SIZE):
            batch_paths = paths[start : start + BATCH_SIZE]
            batch_meta = meta[start : start + BATCH_SIZE]

            results = model.predict(
                batch_paths,
                conf=CONF_THRESHOLD,
                classes=list(CONFUSABLE_IDS.keys()),
                verbose=False,
                device=0,
            )

            for (split, img_path), result in zip(batch_meta, results):
                label_path = PROCESSED_DIR / split / "labels" / (img_path.stem + ".txt")
                has_gun_gt, gun_annotated = gt_info(label_path)

                names, confs = [], []
                for box in result.boxes:
                    cls_id = int(box.cls.item())
                    names.append(CONFUSABLE_IDS.get(cls_id, str(cls_id)))
                    confs.append(f"{float(box.conf.item()):.3f}")

                writer.writerow(
                    [
                        str(img_path),
                        split,
                        has_gun_gt,
                        ";".join(names),
                        ";".join(confs),
                        gun_annotated,
                    ]
                )

            processed += len(batch_paths)
            if processed % 3200 == 0 or processed == len(paths):
                print(f"  {processed}/{len(paths)} frames processed")

    print(f"Done. CSV written to {OUT_CSV}")


if __name__ == "__main__":
    main()
