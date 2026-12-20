"""FP-R évaluation stratifiée du baseline YOLOv8s targeted sur le split test.

Pour chaque frame du split test (2358 images), on utilise la catégorie déjà
calculée dans datasets/processed_targeted/selection_manifest.csv
(confusion_pure / confusion_sans_arme / armes_propres / background_pur) et
on compte les faux positifs du modèle fine-tuné à 3 seuils de confiance.

Règles de comptage FP (par frame) :
- confusion_sans_arme / background_pur : aucune arme GT attendue -> toute
  détection du modèle est un FP.
- confusion_pure / armes_propres : arme(s) GT présente(s) -> une détection
  est un FP si elle ne matche aucune bbox GT de même classe avec IoU >= 0.5
  (appariement glouton par confiance décroissante, un GT ne peut être
  apparié qu'une fois).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import csv
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
MANIFEST = PROJECT_ROOT / "datasets" / "processed_targeted" / "selection_manifest.csv"
TARGETED_TEST_LABELS = PROJECT_ROOT / "datasets" / "processed_targeted" / "test" / "labels"
WEIGHTS = PROJECT_ROOT / "experiments" / "baseline_targeted_v1" / "weights" / "best.pt"
DATA_YAML = PROJECT_ROOT / "configs" / "data_targeted.yaml"
OUT_CSV = PROJECT_ROOT / "experiments" / "fpr_stratified_per_frame.csv"

THRESHOLDS = [0.25, 0.10, 0.05]
IOU_MATCH = 0.5
BATCH_SIZE = 32
CLASS_NAMES = {0: "Handgun", 1: "Machine_Gun"}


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


def match_and_count_fp(preds, gt_boxes):
    """preds: list of (cls_id, xyxy, conf) sorted desc by conf. Returns (n_fp, fp_by_class)."""
    used_gt = [False] * len(gt_boxes)
    n_fp = 0
    fp_by_class = defaultdict(int)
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
            fp_by_class[CLASS_NAMES.get(cls_id, str(cls_id))] += 1
    return n_fp, fp_by_class


def main():
    rows = []
    with MANIFEST.open() as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                rows.append(row)
    print(f"Test frames from manifest: {len(rows)}")

    model = YOLO(str(WEIGHTS))

    per_frame_records = []
    paths = [row["frame_path"] for row in rows]

    for start in range(0, len(paths), BATCH_SIZE):
        batch_rows = rows[start : start + BATCH_SIZE]
        batch_paths = [row["frame_path"] for row in batch_rows]

        results = model.predict(
            batch_paths, conf=min(THRESHOLDS), device=0, verbose=False
        )

        for row, result in zip(batch_rows, results):
            img_path = Path(row["frame_path"])
            label_path = TARGETED_TEST_LABELS / (img_path.stem + ".txt")
            img_w, img_h = result.orig_shape[1], result.orig_shape[0]
            gt_boxes = load_gt(label_path, img_w, img_h)

            all_preds = []
            for box in result.boxes:
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                xyxy = tuple(box.xyxy[0].tolist())
                all_preds.append((cls_id, xyxy, conf))
            all_preds.sort(key=lambda p: -p[2])

            record = {
                "frame": img_path.name,
                "category": row["category"],
                "coco_detections_names": row["coco_detections_names"],
            }
            for thr in THRESHOLDS:
                preds_at_thr = [p for p in all_preds if p[2] >= thr]
                n_fp, fp_by_class = match_and_count_fp(preds_at_thr, gt_boxes)
                record[f"n_fp@{thr}"] = n_fp
                record[f"fp_handgun@{thr}"] = fp_by_class.get("Handgun", 0)
                record[f"fp_machinegun@{thr}"] = fp_by_class.get("Machine_Gun", 0)

            per_frame_records.append(record)

        if (start // BATCH_SIZE) % 10 == 0:
            print(f"  {start + len(batch_rows)}/{len(paths)} frames processed")

    # Write per-frame CSV
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(per_frame_records[0].keys())
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_frame_records)
    print(f"Per-frame FP details written to {OUT_CSV}")

    # Aggregate per category / threshold
    categories = ["confusion_sans_arme", "confusion_pure", "armes_propres", "background_pur"]
    print("\n=== FP-R par catégorie ===")
    summary = {}
    for cat in categories:
        cat_records = [r for r in per_frame_records if r["category"] == cat]
        n = len(cat_records)
        summary[cat] = {"n_frames": n}
        for thr in THRESHOLDS:
            n_frames_with_fp = sum(1 for r in cat_records if r[f"n_fp@{thr}"] > 0)
            total_fp = sum(r[f"n_fp@{thr}"] for r in cat_records)
            fp_handgun = sum(r[f"fp_handgun@{thr}"] for r in cat_records)
            fp_mg = sum(r[f"fp_machinegun@{thr}"] for r in cat_records)
            fpr = n_frames_with_fp / n if n else 0.0
            summary[cat][thr] = {
                "fpr": fpr,
                "n_frames_with_fp": n_frames_with_fp,
                "total_fp": total_fp,
                "fp_handgun": fp_handgun,
                "fp_machinegun": fp_mg,
            }
        print(f"{cat} (n={n}):")
        for thr in THRESHOLDS:
            s = summary[cat][thr]
            print(
                f"  @{thr}: FP-R={s['fpr']:.4f} ({s['n_frames_with_fp']}/{n}), "
                f"total_FP={s['total_fp']} (Handgun={s['fp_handgun']}, MG={s['fp_machinegun']})"
            )

    # Confusable object breakdown @0.25
    print("\n=== FP par objet COCO confusable @0.25 (frames confusion_*) ===")
    obj_fp = defaultdict(int)
    for r in per_frame_records:
        if r["category"] not in ("confusion_pure", "confusion_sans_arme"):
            continue
        names = r["coco_detections_names"].split(";") if r["coco_detections_names"] else []
        for name in set(names):
            obj_fp[name] += r["n_fp@0.25"]
    for name, fp in sorted(obj_fp.items(), key=lambda x: -x[1]):
        print(f"  {name}: {fp}")

    # Overall mAP on the targeted test set (for the report header)
    print("\n=== val() sur test set (mAP) ===")
    metrics = model.val(data=str(DATA_YAML), split="test", device=0, verbose=False)
    print(f"mAP50: {metrics.box.map50:.4f}  mAP50-95: {metrics.box.map:.4f}")

    import json

    out_summary = PROJECT_ROOT / "experiments" / "fpr_stratified_summary.json"
    with out_summary.open("w") as f:
        json.dump(
            {
                "map50_test": float(metrics.box.map50),
                "map50_95_test": float(metrics.box.map),
                "summary": {
                    cat: {
                        "n_frames": summary[cat]["n_frames"],
                        **{
                            str(thr): summary[cat][thr]
                            for thr in THRESHOLDS
                        },
                    }
                    for cat in categories
                },
                "fp_by_confusable_object_at_0.25": dict(obj_fp),
            },
            f,
            indent=2,
        )
    print(f"\nSummary JSON written to {out_summary}")


if __name__ == "__main__":
    main()
