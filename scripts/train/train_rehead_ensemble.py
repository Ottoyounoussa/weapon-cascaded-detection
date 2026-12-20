"""Trains 3 ResNet18 classifiers identical to v2 (original dataset
datasets/rehead/metadata_balanced.csv, fixed class_weights [5.0, 1.0],
identical regularization/augmentation), differing only in their seed
(0, 42, 123), to test whether a voting ensemble reduces variance and
improves FP recall beyond the apparent ceiling of v2 (0.552).

datasets/rehead/ (v1/v2) is never modified by this script.
"""

import os
os.environ["COMET_DISABLE_AUTO_LOGGING"] = "1"
os.environ["COMET_MODE"] = "disabled"

import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_curve, auc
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

EPOCHS = 25
BATCH_SIZE = 32
LR = 1e-4
WEIGHT_DECAY = 1e-3
EARLY_STOP_PATIENCE = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = {0: "false_positive", 1: "true_gun"}
POSITIVE_CLASS_FOR_ROC = 0
CLASS_WEIGHTS = [5.0, 1.0]

MODELS = [("model_a", 0), ("model_b", 42), ("model_c", 123)]

train_tfm = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.3),
    ]
)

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


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_labels, all_preds, all_probs_fp = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs_fp.extend(probs[:, POSITIVE_CLASS_FOR_ROC].cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, labels=[0, 1], zero_division=0
    )
    accuracy = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    macro_f1 = f1.mean()
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": support.tolist(),
        "macro_f1": float(macro_f1),
        "confusion_matrix": cm.tolist(),
        "labels": all_labels,
        "preds": all_preds,
        "probs_fp": all_probs_fp,
    }


def train_one_model(name: str, seed: int):
    output_dir = ENSEMBLE_ROOT / name
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    train_ds = ReheadCSVDataset(MANIFEST, "train", train_tfm)
    val_ds = ReheadCSVDataset(MANIFEST, "val", val_tfm)
    print(f"[{name} seed={seed}] Train: {len(train_ds)} crops, Val: {len(val_ds)} crops")

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, generator=gen
    )
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, 2))
    model = model.to(DEVICE)

    class_weights = torch.tensor(CLASS_WEIGHTS).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = []
    best_macro_f1 = -1.0
    best_metrics = None
    best_val_loss = float("inf")
    epochs_no_improve = 0
    stopped_early_at = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        scheduler.step()
        train_loss = running_loss / len(train_ds)

        val_metrics = evaluate(model, val_loader, criterion)
        print(
            f"[{name}] Epoch {epoch}/{EPOCHS} - train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"FP(R={val_metrics['recall'][0]:.3f} P={val_metrics['precision'][0]:.3f})"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
            }
        )

        torch.save(model.state_dict(), output_dir / "last.pt")
        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(), output_dir / "best.pt")
            best_metrics = val_metrics
            print(f"  [{name}] -> new best (macro_f1={best_macro_f1:.4f})")

        if val_metrics["loss"] < best_val_loss - 1e-4:
            best_val_loss = val_metrics["loss"]
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOP_PATIENCE:
                stopped_early_at = epoch
                print(f"  [{name}] -> early stopping at epoch {epoch}")
                break

    (output_dir / "metrics.json").write_text(json.dumps(history, indent=2))

    cm = best_metrics["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels([CLASS_NAMES[0], CLASS_NAMES[1]])
    ax.set_yticklabels([CLASS_NAMES[0], CLASS_NAMES[1]])
    ax.set_xlabel("Prédiction"); ax.set_ylabel("Vérité terrain")
    ax.set_title(f"{name} (seed={seed}) - matrice de confusion (val)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", color="black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    y_true_fp = [1 if lbl == POSITIVE_CLASS_FOR_ROC else 0 for lbl in best_metrics["labels"]]
    fpr, tpr, _ = roc_curve(y_true_fp, best_metrics["probs_fp"])
    roc_auc = auc(fpr, tpr)

    summary = {
        "seed": seed,
        "epochs_run": len(history),
        "stopped_early_at": stopped_early_at,
        "best_epoch_macro_f1": best_macro_f1,
        "best_val_accuracy": best_metrics["accuracy"],
        "best_val_precision": {CLASS_NAMES[i]: best_metrics["precision"][i] for i in [0, 1]},
        "best_val_recall": {CLASS_NAMES[i]: best_metrics["recall"][i] for i in [0, 1]},
        "best_val_f1": {CLASS_NAMES[i]: best_metrics["f1"][i] for i in [0, 1]},
        "best_val_confusion_matrix": cm,
        "roc_auc_false_positive_detection": roc_auc,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{name}] Final: {json.dumps(summary, indent=2)}")
    return summary


def main():
    all_summaries = {}
    for name, seed in MODELS:
        all_summaries[name] = train_one_model(name, seed)
    (ENSEMBLE_ROOT / "all_models_summary.json").write_text(json.dumps(all_summaries, indent=2))
    print("\n=== All 3 models trained ===")
    for name, s in all_summaries.items():
        print(
            f"{name} (seed={s['seed']}): recall_FP={s['best_val_recall']['false_positive']:.4f} "
            f"precision_FP={s['best_val_precision']['false_positive']:.4f} "
            f"macro_f1={s['best_epoch_macro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
