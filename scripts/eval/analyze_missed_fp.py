"""Analyse d'erreurs : les faux positifs (FP) du val set que Model B (seed=42)
ne parvient pas à filtrer (prédit true_gun alors que le crop est un vrai FP
du baseline).

Ce script produit uniquement la catégorisation factuelle (comptages par
catégorie source, classe, bin de confidence, objet COCO associé) et les
crops correspondants. L'interprétation des patterns est volontairement
laissée à l'utilisateur dans docs/ERROR_ANALYSIS.md (ce script ne conclut
pas à un "pattern dominant").
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

CROSS_DOMAIN_ROOT = _cfg.CROSS_DOMAIN_ROOT
VIDEO_TEMPORAL_ROOT = _cfg.VIDEO_TEMPORAL_ROOT

REHEAD_METADATA = CROSS_DOMAIN_ROOT / "datasets" / "rehead" / "metadata.csv"
CLASSIFIER_WEIGHTS = CROSS_DOMAIN_ROOT / "experiments" / "rehead_ensemble" / "model_b" / "best.pt"
CONFUSABLE_CSV = VIDEO_TEMPORAL_ROOT / "experiments" / "confusable_frames_inference.csv"

OUT_DIR = VIDEO_TEMPORAL_ROOT / "datasets" / "error_analysis"
OUT_CROPS_DIR = OUT_DIR / "missed_fp_crops"
OUT_GRID = OUT_DIR / "grid_missed_fp.png"
OUT_CSV = OUT_DIR / "missed_fp_details.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tfm = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def load_classifier():
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, 2))
    model.load_state_dict(torch.load(CLASSIFIER_WEIGHTS, map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()
    return model


def category_for_frame(row):
    has_gun_gt = row["has_gun_gt"] == "True"
    has_confusable = len(row["coco_detections_names"]) > 0
    if has_confusable and has_gun_gt:
        return "confusion_pure"
    if has_confusable and not has_gun_gt:
        return "confusion_sans_arme"
    if has_gun_gt and not has_confusable:
        return "armes_propres"
    return "background_pur"


def conf_bin(c):
    if c < 0.25:
        return "0.10-0.25"
    if c < 0.50:
        return "0.25-0.50"
    if c < 0.75:
        return "0.50-0.75"
    return "0.75+"


def main():
    OUT_CROPS_DIR.mkdir(parents=True, exist_ok=True)

    # Jointure par nom de fichier : confusable_frames_inference.csv indexe les
    # frames sous datasets/processed/{split}/images/ (dataset complet, 49901
    # frames), alors que les crops FP référencent datasets/processed_targeted/
    # (copie du sous-ensemble ciblé) -- mêmes noms de fichiers, dossiers parents
    # différents.
    frame_info = {}
    with CONFUSABLE_CSV.open() as f:
        for row in csv.DictReader(f):
            frame_info[Path(row["frame_path"]).name] = {
                "category": category_for_frame(row),
                "coco_objects": row["coco_detections_names"].split(";") if row["coco_detections_names"] else [],
            }

    fp_rows = []
    with REHEAD_METADATA.open() as f:
        for row in csv.DictReader(f):
            if int(row["label"]) == 0 and row["split"] == "val":
                fp_rows.append(row)
    print(f"Val FP crops total: {len(fp_rows)}")

    model = load_classifier()
    images = [Image.open(r["crop_path"]).convert("RGB") for r in fp_rows]
    batch = torch.stack([tfm(im) for im in images]).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1)
    probs_fp = probs[:, 0].cpu().tolist()

    missed = []
    for row, p_fp, im in zip(fp_rows, probs_fp, images):
        predicted_true_gun = p_fp < 0.50
        if predicted_true_gun:
            info = frame_info.get(Path(row["source_frame"]).name, {"category": "unknown", "coco_objects": []})
            entry = {
                "crop_path": row["crop_path"],
                "source_frame": row["source_frame"],
                "baseline_confidence": float(row["source_confidence"]),
                "predicted_class": row["source_class"],
                "source_category": info["category"],
                "coco_objects": info["coco_objects"],
                "classifier_prob_false_positive": round(p_fp, 4),
                "confidence_bin": conf_bin(float(row["source_confidence"])),
            }
            missed.append(entry)

    n_missed = len(missed)
    n_correct = len(fp_rows) - n_missed
    print(f"Missed (predicted true_gun, actually FP): {n_missed} / {len(fp_rows)}")
    print(f"Correctly filtered: {n_correct} / {len(fp_rows)}")

    # Copy crops
    for i, entry in enumerate(missed):
        img = Image.open(entry["crop_path"]).convert("RGB")
        out_path = OUT_CROPS_DIR / f"missed_fp_{i:03d}.jpg"
        img.save(out_path, quality=90)
        entry["saved_crop"] = str(out_path)

    with OUT_CSV.open("w", newline="") as f:
        fieldnames = list(missed[0].keys()) if missed else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for entry in missed:
            row = dict(entry)
            row["coco_objects"] = ";".join(row["coco_objects"])
            writer.writerow(row)
    print(f"Details CSV: {OUT_CSV}")

    # Categorization counts
    by_category = Counter(e["source_category"] for e in missed)
    by_class = Counter(e["predicted_class"] for e in missed)
    by_confbin = Counter(e["confidence_bin"] for e in missed)
    coco_counter = Counter()
    for e in missed:
        for obj in e["coco_objects"]:
            coco_counter[obj] += 1

    stats = {
        "n_val_fp_total": len(fp_rows),
        "n_missed": n_missed,
        "n_correctly_filtered": n_correct,
        "by_source_category": dict(by_category),
        "by_predicted_class": dict(by_class),
        "by_confidence_bin": dict(by_confbin),
        "by_coco_object": dict(coco_counter),
    }
    (OUT_DIR / "missed_fp_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

    # Grid visualization
    n_cols, n_rows = 10, 8
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 17))
    for idx in range(n_rows * n_cols):
        ax = axes[idx // n_cols][idx % n_cols]
        ax.axis("off")
        if idx < n_missed:
            img = Image.open(missed[idx]["saved_crop"])
            ax.imshow(img)
            ax.set_title(f"{missed[idx]['predicted_class'][:2]} {missed[idx]['baseline_confidence']:.2f}",
                         fontsize=7)
    fig.suptitle(f"Grille des {n_missed} FP ratés par Model B (val set, argmax 0.5)", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT_GRID, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Grid: {OUT_GRID}")


if __name__ == "__main__":
    main()
