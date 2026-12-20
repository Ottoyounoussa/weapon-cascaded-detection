"""Extract every other frame (indices 0, 2, 4, ...) from each video listed in splits.json.

Frame index N in the filename is the 0-indexed position in the ORIGINAL video, so it can be
mapped back to the 1-indexed COCO `image_id` (image_id = N + 1) by convert_annotations.py.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import json
import time
from pathlib import Path

import cv2

SPLITS_PATH = (_cfg.VIDEO_TEMPORAL_ROOT / "datasets/processed/splits.json")
OUT_ROOT = (_cfg.VIDEO_TEMPORAL_ROOT / "datasets/processed")
JPEG_QUALITY = 90
STRIDE = 2


def extract_video(video_path: Path, out_dir: Path, video_name: str) -> tuple[int, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")

    t0 = time.time()
    n_extracted = 0
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % STRIDE == 0:
            out_path = out_dir / f"{video_name}_frame{frame_idx:06d}.jpg"
            cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            n_extracted += 1
        frame_idx += 1
    cap.release()
    elapsed = time.time() - t0
    return n_extracted, elapsed


def main() -> None:
    with open(SPLITS_PATH) as f:
        splits = json.load(f)

    log_path = OUT_ROOT / "extract_frames.log"
    log_lines = []
    t_start = time.time()
    total_extracted = 0
    total_videos = sum(len(v) for v in splits.values())
    done = 0

    for split_name, entries in splits.items():
        images_dir = OUT_ROOT / split_name / "images"
        for entry in entries:
            video_path = Path(entry["video_path"])
            video_name = entry["video_name"]
            n_extracted, elapsed = extract_video(video_path, images_dir, video_name)
            total_extracted += n_extracted
            done += 1
            line = f"[{done}/{total_videos}] {split_name}/{video_name}: {n_extracted} frames in {elapsed:.2f}s"
            log_lines.append(line)
            if done % 25 == 0 or done == total_videos:
                print(line, flush=True)

    total_elapsed = time.time() - t_start
    log_lines.append(f"\nTOTAL: {total_extracted} frames extracted from {total_videos} videos in {total_elapsed:.1f}s")

    with open(log_path, "w") as f:
        f.write("\n".join(log_lines) + "\n")

    print(f"\nTOTAL: {total_extracted} frames extracted from {total_videos} videos in {total_elapsed:.1f}s")
    print(f"Log saved to {log_path}")


if __name__ == "__main__":
    main()
