"""Decision threshold sweep for the rehead v2 classifier.

Instead of the implicit argmax at 0.5 on the logits, "false_positive" is
predicted if P(false_positive) >= threshold, and the threshold is swept from
0.1 to 0.9 in steps of 0.05 to choose the best precision/recall trade-off on
the false_positive class (the goal of the verification classifier).
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
PROJECT_ROOT = _cfg.CROSS_DOMAIN_ROOT

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model_dir",
    default=str(PROJECT_ROOT / "experiments" / "rehead_classifier_v2"),
    help="Directory containing best.pt (default: v2, for compatibility with existing usage)",
)
parser.add_argument(
    "--manifest",
    default=str(_cfg.REPO_ROOT / "data" / "classifier" / "metadata_balanced.csv"),
    help="CSV manifest (crop_path, label, split) to use for the val split",
)
parser.add_argument("--min_precision_fp", type=float, default=0.6)
args = parser.parse_args()

MODEL_DIR = Path(args.model_dir)
MANIFEST = Path(args.manifest)
WEIGHTS = MODEL_DIR / "best.pt"
OUT_JSON = MODEL_DIR / "optimal_threshold.json"
OUT_PLOT = MODEL_DIR / "threshold_sweep.png"

BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAMES = {0: "false_positive", 1: "true_gun"}
MIN_PRECISION_FP = args.min_precision_fp

val_tfm = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


class ReheadCSVDataset(Dataset):
    def __init__(self, manifest_path: Path, split: str, transform):
        self.transform = transform
        self.rows = []
        with manifest_path.open() as f:
            for row in csv.DictReader(f):
                if row["split"] == split:
                    self.rows.append((row["crop_path"], int(row["label"])))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, label = self.rows[idx]
        img = Image.open(_cfg.WORKSPACE / path).convert("RGB")  # crop paths are workspace-relative
        img = self.transform(img)
        return img, label


def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, 2))
    model.load_state_dict(torch.load(WEIGHTS, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def get_probs_and_labels(model, loader):
    all_labels, all_probs_fp = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            all_labels.extend(labels.tolist())
            all_probs_fp.extend(probs[:, 0].cpu().tolist())  # P(false_positive)
    return np.array(all_labels), np.array(all_probs_fp)


def metrics_at_threshold(labels, probs_fp, threshold):
    preds = (probs_fp >= threshold).astype(int)
    preds = np.where(preds == 1, 0, 1)  # pred=0 (false_positive) if prob>=thr else 1 (true_gun)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=[0, 1], zero_division=0
    )
    accuracy = (preds == labels).mean()
    macro_f1 = f1.mean()
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    return {
        "threshold": round(float(threshold), 2),
        "accuracy": float(accuracy),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "macro_f1": float(macro_f1),
        "confusion_matrix": cm.tolist(),
    }


def main():
    val_ds = ReheadCSVDataset(MANIFEST, "val", val_tfm)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    print(f"Val: {len(val_ds)} crops")

    model = load_model()
    labels, probs_fp = get_probs_and_labels(model, val_loader)

    thresholds = np.arange(0.10, 0.90 + 1e-9, 0.05)
    sweep = [metrics_at_threshold(labels, probs_fp, t) for t in thresholds]

    print(f"{'thr':>5} {'acc':>6} {'macroF1':>8} {'P_fp':>6} {'R_fp':>6} {'F1_fp':>6} {'P_tg':>6} {'R_tg':>6} {'F1_tg':>6}")
    for s in sweep:
        print(
            f"{s['threshold']:>5.2f} {s['accuracy']:>6.3f} {s['macro_f1']:>8.4f} "
            f"{s['precision'][0]:>6.3f} {s['recall'][0]:>6.3f} {s['f1'][0]:>6.3f} "
            f"{s['precision'][1]:>6.3f} {s['recall'][1]:>6.3f} {s['f1'][1]:>6.3f}"
        )

    # Criterion 1: best macro F1
    best_macro_f1_entry = max(sweep, key=lambda s: s["macro_f1"])

    # Criterion 2: best FP recall among thresholds satisfying precision_FP > 0.6
    eligible = [s for s in sweep if s["precision"][0] > MIN_PRECISION_FP]
    best_recall_fp_entry = max(eligible, key=lambda s: s["recall"][0]) if eligible else None

    result = {
        "min_precision_fp_constraint": MIN_PRECISION_FP,
        "best_macro_f1": best_macro_f1_entry,
        "best_recall_fp_with_precision_constraint": best_recall_fp_entry,
        "default_threshold_0.5_equivalent": next(s for s in sweep if abs(s["threshold"] - 0.50) < 1e-6),
        "full_sweep": sweep,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2))
    print(f"\nSaved optimal threshold analysis to {OUT_JSON}")

    print("\n=== Optimal threshold (macro F1) ===")
    print(json.dumps(best_macro_f1_entry, indent=2))
    print("\n=== Optimal threshold (FP recall, FP precision > 0.6) ===")
    print(json.dumps(best_recall_fp_entry, indent=2) if best_recall_fp_entry else "No threshold satisfies precision_FP > 0.6")

    # Plot
    fig, ax = plt.subplots(figsize=(7, 5))
    thr_x = [s["threshold"] for s in sweep]
    ax.plot(thr_x, [s["macro_f1"] for s in sweep], label="macro F1", marker="o")
    ax.plot(thr_x, [s["precision"][0] for s in sweep], label="precision false_positive", marker="s")
    ax.plot(thr_x, [s["recall"][0] for s in sweep], label="recall false_positive", marker="^")
    ax.axhline(MIN_PRECISION_FP, color="gray", linestyle="--", linewidth=1, label=f"precision_FP = {MIN_PRECISION_FP}")
    ax.set_xlabel("Decision threshold (P(false_positive) >= threshold)")
    ax.set_ylabel("Score")
    ax.set_title("v2: decision threshold sweep (val)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_PLOT, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {OUT_PLOT}")


if __name__ == "__main__":
    main()
