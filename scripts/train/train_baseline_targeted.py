"""Vanilla YOLOv8s baseline on the targeted dataset (frames with confusable objects).

This baseline serves as the reference for evaluating the verification framework.
Frame-by-frame, no architectural modification.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import os
os.environ["COMET_DISABLE_AUTO_LOGGING"] = "1"
os.environ["COMET_MODE"] = "disabled"

from pathlib import Path

from ultralytics import YOLO


def main():
    # Absolute paths: a shared conda environment has a global
    # Ultralytics settings.json (~/.config/Ultralytics/settings.json)
    # whose runs_dir points to ANOTHER project (modified by a different
    # session). With relative paths, project="experiments" ends up
    # nested under that foreign runs_dir instead of this project's cwd.
    # Absolute paths work around the issue without touching the shared
    # global settings file (which may be used by other sessions
    # running in parallel).
    project_root = _cfg.VIDEO_TEMPORAL_ROOT

    model = YOLO(str(_cfg.COCO_YOLOV8S_WEIGHTS))  # COCO-pretrained weights as starting point

    results = model.train(
        data=str(_cfg.REPO_ROOT / "configs" / "data_targeted.yaml"),
        epochs=30,
        imgsz=640,
        batch=8,
        device=0,
        project=str(project_root / "experiments"),
        name="baseline_targeted_v1",
        exist_ok=False,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        patience=15,
        close_mosaic=10,
        save=True,
        save_period=10,
        plots=True,
        val=True,
        seed=0,
        deterministic=True,
        workers=4,
        amp=True,
    )

    print(f"\n=== Baseline targeted finished ===")
    print(f"mAP50 : {results.box.map50:.4f}")
    print(f"mAP50-95 : {results.box.map:.4f}")


if __name__ == "__main__":
    main()
