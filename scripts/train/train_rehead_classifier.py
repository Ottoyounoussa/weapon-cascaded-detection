"""ResNet18 training for binary verification (true_gun vs false_positive).

Pipeline: baseline YOLOv8s detects -> classifier verifies -> filters FPs.

Uses metadata_balanced.csv (5:1 ratio per split, non-destructive subsampling
of the raw dataset) through a custom CSV Dataset rather than ImageFolder,
to respect the balancing already decided without duplicating files on
disk (see docs/REHEAD_DATASET_REPORT.md).
"""

import os
os.environ["COMET_DISABLE_AUTO_LOGGING"] = "1"
os.environ["COMET_MODE"] = "disabled"

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
PROJECT_ROOT = _cfg.CROSS_DOMAIN_ROOT
DATA_ROOT = PROJECT_ROOT / "datasets" / "rehead"
MANIFEST = _cfg.REPO_ROOT / "data" / "classifier" / "metadata_balanced.csv"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "rehead_classifier_v1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS = 30
BATCH_SIZE = 32
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Class convention fixed by metadata.csv (`label` column):
# 0 = false_positive (critical/minority class), 1 = true_gun (majority).
CLASS_NAMES = {0: "false_positive", 1: "true_gun"}
POSITIVE_CLASS_FOR_ROC = 0  # ROC is plotted for FP detection (the classifier's objective)

train_tfm = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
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


def main():
    train_ds = ReheadCSVDataset(MANIFEST, "train", train_tfm)
    val_ds = ReheadCSVDataset(MANIFEST, "val", val_tfm)
    print(f"Train: {len(train_ds)} crops, Val: {len(val_ds)} crops")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)  # 2 classes: false_positive(0), true_gun(1)
    model = model.to(DEVICE)

    # Class weights: higher on the minority/critical class
    # false_positive (index 0), which remains the minority even after 5:1
    # balancing (330 FP vs 1650 true_gun in train). Index aligned with CLASS_NAMES.
    class_weights = torch.tensor([5.0, 1.0]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = []
    best_macro_f1 = -1.0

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
            f"Epoch {epoch}/{EPOCHS} - train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"FP(f1={val_metrics['f1'][0]:.3f} P={val_metrics['precision'][0]:.3f} R={val_metrics['recall'][0]:.3f}) "
            f"TG(f1={val_metrics['f1'][1]:.3f} P={val_metrics['precision'][1]:.3f} R={val_metrics['recall'][1]:.3f})"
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
                "val_confusion_matrix": val_metrics["confusion_matrix"],
                "lr": scheduler.get_last_lr()[0],
            }
        )

        torch.save(model.state_dict(), OUTPUT_DIR / "last.pt")
        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            torch.save(model.state_dict(), OUTPUT_DIR / "best.pt")
            best_metrics = val_metrics
            print(f"  -> new best (macro_f1={best_macro_f1:.4f}), saved best.pt")

    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(history, indent=2))

    # Confusion matrix plot (best checkpoint)
    cm = best_metrics["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels([CLASS_NAMES[0], CLASS_NAMES[1]])
    ax.set_yticklabels([CLASS_NAMES[0], CLASS_NAMES[1]])
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Vérité terrain")
    ax.set_title("Matrice de confusion (best.pt, val)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", color="black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ROC curve for false_positive detection (best checkpoint)
    y_true_fp = [1 if lbl == POSITIVE_CLASS_FOR_ROC else 0 for lbl in best_metrics["labels"]]
    fpr, tpr, _ = roc_curve(y_true_fp, best_metrics["probs_fp"])
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("Taux de faux positifs (sur la tâche binaire du classifier)")
    ax.set_ylabel("Taux de vrais positifs")
    ax.set_title("ROC - détection false_positive (best.pt, val)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)

    summary = {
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
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== Final summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
