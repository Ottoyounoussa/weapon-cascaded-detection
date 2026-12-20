"""Evaluates the ensemble of 3 classifiers (rehead_ensemble/model_{a,b,c}) on the
same val set as v2 (1005 true_gun + 201 FP, datasets/rehead/metadata_balanced.csv),
with two aggregation strategies:
- Majority vote: at least 2/3 models predict true_gun -> true_gun.
- Weighted average: mean of the 3 P(false_positive) probabilities, threshold 0.5.

Also compares the individual models against each other and against v2.
"""
import csv
import json
from pathlib import Path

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
CROSS_DOMAIN_ROOT = _cfg.CROSS_DOMAIN_ROOT
DATA_ROOT = CROSS_DOMAIN_ROOT / "datasets" / "rehead"
MANIFEST = _cfg.REPO_ROOT / "data" / "classifier" / "metadata_balanced.csv"
ENSEMBLE_ROOT = CROSS_DOMAIN_ROOT / "experiments" / "rehead_ensemble"
OUT_JSON = ENSEMBLE_ROOT / "ensemble_evaluation.json"

MODEL_NAMES = ["model_a", "model_b", "model_c"]
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAMES = {0: "false_positive", 1: "true_gun"}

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


def load_model(weights_path):
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, 2))
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()
    return model


def get_probs(model, loader):
    """Returns list of P(false_positive) per sample, in loader order."""
    probs_fp = []
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(DEVICE)
            out = model(images)
            p = torch.softmax(out, dim=1)
            probs_fp.extend(p[:, 0].cpu().tolist())
    return probs_fp


def metrics_from_preds(labels, preds):
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=[0, 1], zero_division=0
    )
    accuracy = sum(p == l for p, l in zip(preds, labels)) / len(labels)
    macro_f1 = f1.mean()
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    return {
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
    labels = [lbl for _, lbl in val_ds.rows]
    print(f"Val: {len(val_ds)} crops")

    all_probs = {}
    for name in MODEL_NAMES:
        weights_path = ENSEMBLE_ROOT / name / "best.pt"
        model = load_model(weights_path)
        probs_fp = get_probs(model, val_loader)
        all_probs[name] = probs_fp
        preds = [0 if p >= 0.5 else 1 for p in probs_fp]
        m = metrics_from_preds(labels, preds)
        print(
            f"{name}: recall_FP={m['recall'][0]:.4f} precision_FP={m['precision'][0]:.4f} "
            f"macro_f1={m['macro_f1']:.4f}"
        )

    results = {"individual": {}, "ensemble": {}}
    for name in MODEL_NAMES:
        preds = [0 if p >= 0.5 else 1 for p in all_probs[name]]
        results["individual"][name] = metrics_from_preds(labels, preds)

    # Majority vote: each model votes 0 (false_positive) or 1 (true_gun)
    # via argmax (P(fp)>=0.5 -> 0). >=2/3 "true_gun" (1) votes -> true_gun.
    votes = []
    for i in range(len(labels)):
        model_votes = [0 if all_probs[name][i] >= 0.5 else 1 for name in MODEL_NAMES]
        votes.append(1 if sum(model_votes) >= 2 else 0)
    results["ensemble"]["majority_vote"] = metrics_from_preds(labels, votes)
    print(
        f"Vote majoritaire: recall_FP={results['ensemble']['majority_vote']['recall'][0]:.4f} "
        f"precision_FP={results['ensemble']['majority_vote']['precision'][0]:.4f} "
        f"macro_f1={results['ensemble']['majority_vote']['macro_f1']:.4f}"
    )

    # Weighted average: mean of the 3 P(false_positive), threshold 0.5
    avg_preds = []
    for i in range(len(labels)):
        avg_prob_fp = sum(all_probs[name][i] for name in MODEL_NAMES) / len(MODEL_NAMES)
        avg_preds.append(0 if avg_prob_fp >= 0.5 else 1)
    results["ensemble"]["weighted_average"] = metrics_from_preds(labels, avg_preds)
    print(
        f"Moyenne pondérée: recall_FP={results['ensemble']['weighted_average']['recall'][0]:.4f} "
        f"precision_FP={results['ensemble']['weighted_average']['precision'][0]:.4f} "
        f"macro_f1={results['ensemble']['weighted_average']['macro_f1']:.4f}"
    )

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
