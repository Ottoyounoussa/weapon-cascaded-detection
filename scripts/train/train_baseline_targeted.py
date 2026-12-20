"""Baseline YOLOv8s vanilla sur dataset ciblé (frames avec objets confusables).

Ce baseline sert de référence pour évaluer le framework de re-vérification (Phase future).
Frame-par-frame, aucune modification architecture.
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
    # Chemins absolus : l'environnement conda partagé "yolovit" a un
    # settings.json Ultralytics global (~/.config/Ultralytics/settings.json)
    # dont le runs_dir pointe vers un AUTRE projet (pollué par une session
    # tierce). Avec des chemins relatifs, project="experiments" se retrouve
    # imbriqué sous ce runs_dir étranger au lieu du cwd de ce projet. Des
    # chemins absolus contournent ce problème sans toucher au fichier de
    # settings global partagé (qui pourrait être utilisé par d'autres
    # sessions en parallèle).
    project_root = _cfg.VIDEO_TEMPORAL_ROOT

    model = YOLO(str(_cfg.COCO_YOLOV8S_WEIGHTS))  # Pré-entraîné COCO comme point de départ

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

    print(f"\n=== Baseline targeted terminé ===")
    print(f"mAP50 : {results.box.map50:.4f}")
    print(f"mAP50-95 : {results.box.map:.4f}")


if __name__ == "__main__":
    main()
