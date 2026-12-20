"""Measures the inference cost of the pipeline (baseline YOLOv8s + classifier
ResNet18 Model B) vs baseline alone, on 100 test set frames, on GPU
(RTX 3050 Ti) and CPU.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO

VIDEO_TEMPORAL_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
CROSS_DOMAIN_ROOT = _cfg.CROSS_DOMAIN_ROOT

BASELINE_WEIGHTS = VIDEO_TEMPORAL_ROOT / "experiments" / "baseline_targeted_v1" / "weights" / "best.pt"
CLASSIFIER_WEIGHTS = CROSS_DOMAIN_ROOT / "experiments" / "rehead_ensemble" / "model_b" / "best.pt"
TEST_IMAGES = VIDEO_TEMPORAL_ROOT / "datasets" / "processed_targeted" / "test" / "images"

OUT_MD = VIDEO_TEMPORAL_ROOT / "docs" / "INFERENCE_COST.md"
OUT_CSV = VIDEO_TEMPORAL_ROOT / "data" / "inference_timings.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

N_FRAMES = 100
CONF_INFERENCE = 0.10
PAD_FRAC = 0.20


def pad_and_clip(box, img_w, img_h, pad_frac=0.20):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    px, py = w * pad_frac, h * pad_frac
    return (max(0, x1 - px), max(0, y1 - py), min(img_w, x2 + px), min(img_h, y2 + py))


def load_classifier(device):
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, 2))
    model.load_state_dict(torch.load(CLASSIFIER_WEIGHTS, map_location=device, weights_only=True))
    model.to(device).eval()
    return model


clf_tfm = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def run_device(device_str, img_paths):
    device = torch.device(device_str)
    yolo_device = 0 if device_str == "cuda" else "cpu"
    yolo_model = YOLO(str(BASELINE_WEIGHTS))
    classifier = load_classifier(device)

    # Warmup
    for img_path in img_paths[:5]:
        _ = yolo_model.predict(str(img_path), conf=CONF_INFERENCE, device=yolo_device, verbose=False, save=False)

    baseline_times = []
    classifier_times = []
    total_crops = 0
    pipeline_times = []

    for img_path in img_paths:
        t0 = time.perf_counter()
        result = yolo_model.predict(str(img_path), conf=CONF_INFERENCE, device=yolo_device, verbose=False, save=False)[0]
        t1 = time.perf_counter()
        baseline_times.append(t1 - t0)

        img_w, img_h = result.orig_shape[1], result.orig_shape[0]
        dets = [(int(b.cls.item()), tuple(b.xyxy[0].tolist())) for b in result.boxes]
        total_crops += len(dets)

        if dets:
            pil_img = Image.open(img_path).convert("RGB")
            crops = []
            for cls_id, box in dets:
                px1, py1, px2, py2 = pad_and_clip(box, img_w, img_h, PAD_FRAC)
                if px2 - px1 >= 2 and py2 - py1 >= 2:
                    crops.append(pil_img.crop((px1, py1, px2, py2)))
            if crops:
                t2 = time.perf_counter()
                batch = torch.stack([clf_tfm(c) for c in crops]).to(device)
                with torch.no_grad():
                    _ = classifier(batch)
                if device_str == "cuda":
                    torch.cuda.synchronize()
                t3 = time.perf_counter()
                classifier_times.append((t3 - t2) / len(crops))
                pipeline_times.append((t1 - t0) + (t3 - t2))
            else:
                pipeline_times.append(t1 - t0)
        else:
            pipeline_times.append(t1 - t0)

    return {
        "baseline_mean_s": sum(baseline_times) / len(baseline_times),
        "classifier_mean_s_per_crop": sum(classifier_times) / len(classifier_times) if classifier_times else 0.0,
        "pipeline_mean_s": sum(pipeline_times) / len(pipeline_times),
        "total_crops": total_crops,
        "mean_crops_per_frame": total_crops / len(img_paths),
        "n_frames": len(img_paths),
    }


def main():
    img_paths = sorted(TEST_IMAGES.glob("*.jpg"))[:N_FRAMES]
    print(f"Frames used: {len(img_paths)}")

    results = {}
    print("=== GPU ===")
    try:
        results["gpu"] = run_device("cuda", img_paths)
        print(json.dumps(results["gpu"], indent=2))
    except Exception as e:
        results["gpu"] = {"error": str(e)}
        print(f"GPU measurement failed: {e}")

    print("=== CPU ===")
    try:
        results["cpu"] = run_device("cpu", img_paths)
        print(json.dumps(results["cpu"], indent=2))
    except Exception as e:
        results["cpu"] = {"error": str(e)}
        print(f"CPU measurement failed: {e}")

    rows = ["device,config,mean_time_s,fps"]
    lines = ["# Cout d'inference : baseline seul vs pipeline complet\n"]
    lines.append(f"Mesure sur {len(img_paths)} frames du test set, conf inference=0.10, padding crop=20%.\n")
    lines.append("| Config | Temps/frame (GPU) | FPS GPU | Temps/frame (CPU) | FPS CPU |")
    lines.append("|---|---|---|---|---|")

    for cfg_name, key_baseline, key_pipeline in [("Baseline seul", "baseline_mean_s", None), ("Pipeline (Baseline + Model B)", None, "pipeline_mean_s")]:
        gpu = results.get("gpu", {})
        cpu = results.get("cpu", {})
        if cfg_name == "Baseline seul":
            gpu_t = gpu.get("baseline_mean_s")
            cpu_t = cpu.get("baseline_mean_s")
        else:
            gpu_t = gpu.get("pipeline_mean_s")
            cpu_t = cpu.get("pipeline_mean_s")
        gpu_fps = 1 / gpu_t if gpu_t else None
        cpu_fps = 1 / cpu_t if cpu_t else None
        lines.append(
            f"| {cfg_name} | {gpu_t*1000:.2f} ms | {gpu_fps:.1f} | {cpu_t*1000:.2f} ms | {cpu_fps:.2f} |"
            if gpu_t and cpu_t else f"| {cfg_name} | N/A | N/A | N/A | N/A |"
        )
        if gpu_t:
            rows.append(f"gpu,{cfg_name},{gpu_t},{gpu_fps}")
        if cpu_t:
            rows.append(f"cpu,{cfg_name},{cpu_t},{cpu_fps}")

    if "gpu" in results and "error" not in results["gpu"]:
        overhead_pct = (results["gpu"]["pipeline_mean_s"] - results["gpu"]["baseline_mean_s"]) / results["gpu"]["baseline_mean_s"] * 100
        lines.append(f"\nOverhead relatif du classifier (GPU) : +{overhead_pct:.1f}% de temps par frame vs baseline seul.")
        lines.append(f"\nNombre moyen de crops par frame (test set, conf=0.10) : {results['gpu']['mean_crops_per_frame']:.3f} ({results['gpu']['total_crops']} crops / {results['gpu']['n_frames']} frames).")
        lines.append(f"\nTemps classifier par crop (GPU) : {results['gpu']['classifier_mean_s_per_crop']*1000:.3f} ms.")

    if "cpu" in results and "error" not in results["cpu"]:
        overhead_pct_cpu = (results["cpu"]["pipeline_mean_s"] - results["cpu"]["baseline_mean_s"]) / results["cpu"]["baseline_mean_s"] * 100
        lines.append(f"\nOverhead relatif du classifier (CPU) : +{overhead_pct_cpu:.1f}% de temps par frame vs baseline seul.")

    OUT_MD.write_text("\n".join(lines))
    OUT_CSV.write_text("\n".join(rows))
    print(f"Report: {OUT_MD}")
    print(f"CSV: {OUT_CSV}")


if __name__ == "__main__":
    main()
