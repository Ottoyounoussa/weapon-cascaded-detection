"""Build datasets/processed_targeted/ from the categorized confusable-frame CSV.

Composition strategy (per split, to preserve the original video-based
train/val/test partition and avoid any leakage):
- 100% of "confusion_pure"      (weapon GT + confusable COCO object)
- 100% of "confusion_sans_arme" (confusable COCO object, no weapon GT)
- ~30% random of "armes_propres" (weapon GT, no confusable object)
- ~10% random of "background_pur" (nothing)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import random
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd

CSV_PATH = (_cfg.VIDEO_TEMPORAL_ROOT / "experiments/confusable_frames_inference.csv")
PROCESSED_DIR = (_cfg.VIDEO_TEMPORAL_ROOT / "datasets/processed")
OUT_DIR = (_cfg.VIDEO_TEMPORAL_ROOT / "datasets/processed_targeted")

ARMES_PROPRES_FRAC = 0.30
BACKGROUND_FRAC = 0.10
SEED = 42

SPLITS = ["train", "val", "test"]


def categorize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["has_gun_gt"] = df["has_gun_gt"].astype(str) == "True"
    df["coco_detections_names"] = df["coco_detections_names"].fillna("")
    df["has_confusable"] = df["coco_detections_names"].str.len() > 0

    def cat(row):
        if row["has_confusable"] and row["has_gun_gt"]:
            return "confusion_pure"
        if row["has_confusable"] and not row["has_gun_gt"]:
            return "confusion_sans_arme"
        if row["has_gun_gt"] and not row["has_confusable"]:
            return "armes_propres"
        return "background_pur"

    df["category"] = df.apply(cat, axis=1)
    return df


def select_rows(df: pd.DataFrame, rng: random.Random) -> pd.DataFrame:
    keep_frames = []
    for split in SPLITS:
        split_df = df[df["split"] == split]
        for cat_name, frac in [
            ("confusion_pure", 1.0),
            ("confusion_sans_arme", 1.0),
            ("armes_propres", ARMES_PROPRES_FRAC),
            ("background_pur", BACKGROUND_FRAC),
        ]:
            pool = split_df[split_df["category"] == cat_name]
            if frac >= 1.0:
                keep_frames.append(pool)
            else:
                n = round(len(pool) * frac)
                idx = rng.sample(list(pool.index), min(n, len(pool)))
                keep_frames.append(pool.loc[idx])
    return pd.concat(keep_frames).sort_values(["split", "frame_path"])


def copy_files(df: pd.DataFrame):
    counts = Counter()
    empty_label_counts = Counter()
    for _, row in df.iterrows():
        split = row["split"]
        img_path = Path(row["frame_path"])
        label_path = PROCESSED_DIR / split / "labels" / (img_path.stem + ".txt")

        out_img_dir = OUT_DIR / split / "images"
        out_lbl_dir = OUT_DIR / split / "labels"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(img_path, out_img_dir / img_path.name)

        out_label_path = out_lbl_dir / (img_path.stem + ".txt")
        if label_path.exists() and label_path.stat().st_size > 0:
            shutil.copy2(label_path, out_label_path)
        else:
            out_label_path.write_text("")
            empty_label_counts[split] += 1

        counts[split] += 1
    return counts, empty_label_counts


def main():
    rng = random.Random(SEED)
    df = pd.read_csv(CSV_PATH, keep_default_na=False)
    df = categorize(df)

    print("=== Source category counts (full dataset) ===")
    print(df.groupby(["category", "split"]).size().unstack(fill_value=0))

    selected = select_rows(df, rng)
    print(f"\nSelected {len(selected)} / {len(df)} frames for targeted dataset")
    print(selected.groupby(["category", "split"]).size().unstack(fill_value=0))

    counts, empty_counts = copy_files(selected)
    print("\n=== Copied files per split ===")
    for split in SPLITS:
        total = counts.get(split, 0)
        empty = empty_counts.get(split, 0)
        print(f"{split}: {total} images ({total - empty} with labels, {empty} empty/background)")

    selected.to_csv(OUT_DIR / "selection_manifest.csv", index=False)
    print(f"\nManifest saved to {OUT_DIR / 'selection_manifest.csv'}")


if __name__ == "__main__":
    main()
