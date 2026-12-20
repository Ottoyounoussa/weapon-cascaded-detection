"""Repository-level path configuration.

All scripts resolve their inputs and outputs from the roots below. By default
everything lives under ./workspace (git-ignored); override with the
JCS_WORKSPACE environment variable, or with the per-root variables.

Expected layout (mirrors the layout used for the experiments):

    <workspace>/
        video_temporal/        # Ruiz-Santaquiteria frames, targeted YOLO dataset, detector run, outputs
            datasets/ruiz_santaquiteria_raw/Gun_Action_Recognition_Dataset/
            datasets/processed/            (split_videos, extract_frames, convert_annotations)
            datasets/processed_targeted/   (build_targeted_dataset)
            experiments/baseline_targeted_v1/weights/best.pt
        cross_domain/          # verification-classifier crops and checkpoints
            datasets/rehead/{train,val}/{false_positive,true_gun}/
            experiments/rehead_ensemble/model_b/best.pt
            experiments/rehead_classifier_v2/best.pt
        ai_weapons/            # AI Weapons (Roboflow, CC BY 4.0) cross-domain images
            images/  MANIFEST.csv
        weights/yolov8s.pt     # COCO-pretrained YOLOv8s (Ultralytics)
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("JCS_WORKSPACE", REPO_ROOT / "workspace"))

VIDEO_TEMPORAL_ROOT = Path(os.environ.get("JCS_VIDEO_TEMPORAL_ROOT", WORKSPACE / "video_temporal"))
CROSS_DOMAIN_ROOT = Path(os.environ.get("JCS_CROSS_DOMAIN_ROOT", WORKSPACE / "cross_domain"))
AI_WEAPONS_ROOT = Path(os.environ.get("JCS_AI_WEAPONS_ROOT", WORKSPACE / "ai_weapons"))
COCO_YOLOV8S_WEIGHTS = Path(os.environ.get("JCS_COCO_YOLOV8S", WORKSPACE / "weights" / "yolov8s.pt"))

DETECTOR_WEIGHTS = VIDEO_TEMPORAL_ROOT / "experiments" / "baseline_targeted_v1" / "weights" / "best.pt"
CLASSIFIER_MODEL_B_WEIGHTS = CROSS_DOMAIN_ROOT / "experiments" / "rehead_ensemble" / "model_b" / "best.pt"
CLASSIFIER_V2_WEIGHTS = CROSS_DOMAIN_ROOT / "experiments" / "rehead_classifier_v2" / "best.pt"
