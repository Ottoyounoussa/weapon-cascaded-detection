"""Split Ruiz-Santaquiteria videos into train/val/test, stratified by class, split at the video level.

Ratios ~70/15/15 per class: train = floor(n*0.7), val = round(n*0.15), test = n - train - val.
Reproducible with seed=42.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import json
import random
from pathlib import Path

RAW_ROOT = (_cfg.VIDEO_TEMPORAL_ROOT / "datasets/ruiz_santaquiteria_raw/Gun_Action_Recognition_Dataset")
OUT_PATH = (_cfg.VIDEO_TEMPORAL_ROOT / "datasets/processed/splits.json")
CLASSES = ["Handgun", "Machine_Gun", "No_Gun"]
SEED = 42


def list_videos(class_name: str) -> list[str]:
    class_dir = RAW_ROOT / class_name
    return sorted(p.name for p in class_dir.iterdir() if p.is_dir() and (p / "video.mp4").is_file())


def split_class(video_names: list[str], seed: int) -> tuple[list[str], list[str], list[str]]:
    videos = list(video_names)
    rng = random.Random(seed)
    rng.shuffle(videos)
    n = len(videos)
    n_train = int(n * 0.7)
    n_val = round(n * 0.15)
    n_test = n - n_train - n_val
    train = videos[:n_train]
    val = videos[n_train:n_train + n_val]
    test = videos[n_train + n_val:]
    assert len(test) == n_test
    return train, val, test


def main() -> None:
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    counts: dict[str, dict[str, int]] = {}

    for class_name in CLASSES:
        videos = list_videos(class_name)
        train, val, test = split_class(videos, SEED)
        counts[class_name] = {"train": len(train), "val": len(val), "test": len(test), "total": len(videos)}

        for split_name, names in (("train", train), ("val", val), ("test", test)):
            for name in names:
                video_dir = RAW_ROOT / class_name / name
                splits[split_name].append({
                    "video_name": name,
                    "class": class_name,
                    "video_path": str(video_dir / "video.mp4"),
                    "label_path": str(video_dir / "label.json") if class_name != "No_Gun" else None,
                })

    # Overlap check: no video name should appear in more than one split.
    seen: dict[str, str] = {}
    overlaps = []
    for split_name, entries in splits.items():
        for entry in entries:
            name = entry["video_name"]
            if name in seen:
                overlaps.append((name, seen[name], split_name))
            seen[name] = split_name
    if overlaps:
        raise RuntimeError(f"Overlap detected between splits: {overlaps}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(splits, f, indent=2)

    print("=== Split counts per class ===")
    for class_name, c in counts.items():
        print(f"{class_name}: train={c['train']} val={c['val']} test={c['test']} (total={c['total']})")

    print("\n=== Split totals ===")
    for split_name in ("train", "val", "test"):
        print(f"{split_name}: {len(splits[split_name])} videos")

    print(f"\nOverlap check: {'OK, no overlap' if not overlaps else 'FAILED'}")
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
