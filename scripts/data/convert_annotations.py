"""Convert Ruiz-Santaquiteria COCO-style annotations to Ultralytics YOLO label files.

For each frame image already extracted by extract_frames.py, write a matching YOLO label
file (same stem, .txt extension) so that every image has exactly one label file (possibly
empty, meaning "background", i.e. no weapon visible in that frame).

Class mapping: Handgun -> 0, Machine_Gun -> 1. No_Gun videos have no label.json and always
produce empty label files.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import json
import re
from pathlib import Path

SPLITS_PATH = (_cfg.VIDEO_TEMPORAL_ROOT / "datasets/processed/splits.json")
OUT_ROOT = (_cfg.VIDEO_TEMPORAL_ROOT / "datasets/processed")

CLASS_ID = {"Handgun": 0, "Machine_Gun": 1}
FRAME_RE = re.compile(r"^(?P<video_name>.+)_frame(?P<idx>\d{6})\.jpg$")


def load_label_json(video_dir: Path) -> tuple[dict, str]:
    """Return (parsed COCO dict, filename used). Falls back to label_antiguo.json."""
    label_path = video_dir / "label.json"
    used = "label.json"
    if not label_path.is_file():
        alt = video_dir / "label_antiguo.json"
        if alt.is_file():
            label_path = alt
            used = "label_antiguo.json"
        else:
            raise FileNotFoundError(f"No label.json or label_antiguo.json in {video_dir}")
    with open(label_path) as f:
        return json.load(f), used


def build_index(coco: dict) -> tuple[dict[int, tuple[int, int]], dict[int, list[dict]]]:
    image_size = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)
    return image_size, anns_by_image


def bbox_to_yolo_line(bbox: list[float], img_w: int, img_h: int, class_id: int) -> str:
    x, y, w, h = bbox
    xc = (x + w / 2) / img_w
    yc = (y + h / 2) / img_h
    wn = w / img_w
    hn = h / img_h
    xc, yc, wn, hn = (min(max(v, 0.0), 1.0) for v in (xc, yc, wn, hn))
    return f"{class_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}"


def frame_files_for_video(images_dir: Path, video_name: str) -> list[tuple[int, Path]]:
    out = []
    for p in images_dir.glob(f"{video_name}_frame*.jpg"):
        m = FRAME_RE.match(p.name)
        if m and m.group("video_name") == video_name:
            out.append((int(m.group("idx")), p))
    return sorted(out)


def main() -> None:
    with open(SPLITS_PATH) as f:
        splits = json.load(f)

    stats = {s: {"images": 0, "labels": 0, "annotated": 0, "background": 0, "bboxes": 0} for s in splits}
    anomalies = {"label_antiguo": [], "low_annotation_coverage": [], "out_of_range_bbox": 0}

    for split_name, entries in splits.items():
        images_dir = OUT_ROOT / split_name / "images"
        labels_dir = OUT_ROOT / split_name / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)

        for entry in entries:
            video_name = entry["video_name"]
            class_name = entry["class"]
            frames = frame_files_for_video(images_dir, video_name)
            stats[split_name]["images"] += len(frames)

            if class_name == "No_Gun":
                for idx, img_path in frames:
                    label_path = labels_dir / (img_path.stem + ".txt")
                    label_path.write_text("")
                    stats[split_name]["labels"] += 1
                    stats[split_name]["background"] += 1
                continue

            video_dir = Path(entry["video_path"]).parent
            coco, used = load_label_json(video_dir)
            if used == "label_antiguo.json":
                anomalies["label_antiguo"].append(f"{class_name}/{video_name}")
            image_size, anns_by_image = build_index(coco)
            class_id = CLASS_ID[class_name]

            n_annotated_frames = 0
            for idx, img_path in frames:
                image_id = idx + 1  # COCO image ids are 1-indexed sequential frame numbers
                label_path = labels_dir / (img_path.stem + ".txt")
                anns = anns_by_image.get(image_id, [])
                if anns:
                    w, h = image_size.get(image_id, (None, None))
                    if w is None:
                        w, h = next(iter(image_size.values()))
                    lines = []
                    for ann in anns:
                        x, y, bw, bh = ann["bbox"]
                        if x < 0 or y < 0 or x + bw > w or y + bh > h:
                            anomalies["out_of_range_bbox"] += 1
                        lines.append(bbox_to_yolo_line(ann["bbox"], w, h, class_id))
                    label_path.write_text("\n".join(lines) + "\n")
                    stats[split_name]["annotated"] += 1
                    stats[split_name]["bboxes"] += len(lines)
                    n_annotated_frames += 1
                else:
                    label_path.write_text("")
                    stats[split_name]["background"] += 1
                stats[split_name]["labels"] += 1

            coverage = n_annotated_frames / len(frames) if frames else 0.0
            if coverage < 0.05:
                anomalies["low_annotation_coverage"].append(
                    f"{class_name}/{video_name}: {n_annotated_frames}/{len(frames)} ({coverage:.1%})"
                )

    # Consistency check: every image has exactly one matching label file.
    consistency_ok = True
    for split_name in splits:
        images_dir = OUT_ROOT / split_name / "images"
        labels_dir = OUT_ROOT / split_name / "labels"
        img_stems = {p.stem for p in images_dir.glob("*.jpg")}
        lbl_stems = {p.stem for p in labels_dir.glob("*.txt")}
        if img_stems != lbl_stems:
            consistency_ok = False
            missing = img_stems - lbl_stems
            extra = lbl_stems - img_stems
            print(f"MISMATCH in {split_name}: missing labels={len(missing)}, extra labels={len(extra)}")

    print("=== Conversion stats per split ===")
    for split_name, s in stats.items():
        print(f"{split_name}: images={s['images']} labels={s['labels']} annotated={s['annotated']} "
              f"background={s['background']} bboxes={s['bboxes']}")

    print("\n=== Anomalies ===")
    print(f"label_antiguo.json used: {anomalies['label_antiguo']}")
    print(f"Videos with <5% frame coverage: {len(anomalies['low_annotation_coverage'])}")
    for a in anomalies["low_annotation_coverage"]:
        print(f"  {a}")
    print(f"Out-of-range bboxes (clamped): {anomalies['out_of_range_bbox']}")

    print(f"\nImage/label consistency: {'OK' if consistency_ok else 'FAILED'}")

    report = {"stats": stats, "anomalies": anomalies, "consistency_ok": consistency_ok}
    with open(OUT_ROOT / "convert_annotations_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {OUT_ROOT / 'convert_annotations_report.json'}")


if __name__ == "__main__":
    main()
