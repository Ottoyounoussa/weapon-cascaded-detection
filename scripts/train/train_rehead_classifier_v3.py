"""ResNet18 v3 training for binary verification (true_gun vs false_positive).

Differences vs v2 (experiments/rehead_classifier_v2):
- Combined dataset: true_gun = full v1 pool (datasets/rehead/, not
  subsampled); false_positive = v1 pool + low-confidence extension
  + synthetic augmentations (datasets/rehead_extended/, weapon-video-temporal),
  i.e. 1485 train / 299 val instead of 330/201.
- class_weights [4.15, 1.0] recomputed on the new true_gun:FP ratio
  (6170:1485 ≈ 4.15:1 in train), instead of [5.0, 1.0] and the manual
  5:1 subsampling used in v1/v2: here the full true_gun pool is kept
  rather than truncated, and class_weights compensates for the remaining
  natural ratio (~4.15:1).
- Regularization and augmentation identical to v2 (dropout 0.5, weight_decay
  1e-3, stronger ColorJitter + RandomAffine + RandomErasing).
- Early stopping with patience=5 on val_loss, max 25 epochs (instead of 20).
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
CROSS_DOMAIN_ROOT = _cfg.CROSS_DOMAIN_ROOT
REHEAD_V1 = CROSS_DOMAIN_ROOT / "datasets" / "rehead"
REHEAD_EXTENDED = _cfg.VIDEO_TEMPORAL_ROOT / "datasets" / "rehead_extended"

OUTPUT_DIR = CROSS_DOMAIN_ROOT / "experiments" / "rehead_classifier_v3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
COMBINED_MANIFEST = OUTPUT_DIR / "dataset_manifest.csv"

EPOCHS = 25
BATCH_SIZE = 32
LR = 1e-4
WEIGHT_DECAY = 1e-3
EARLY_STOP_PATIENCE = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = {0: "false_positive", 1: "true_gun"}
POSITIVE_CLASS_FOR_ROC = 0
CLASS_WEIGHTS = [4.15, 1.0]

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


def build_combined_manifest():
    """Combine true_gun (full v1 pool) + false_positive (v1 + low-confidence
    extension + train augmentations) into a single manifest
    (crop_path, label, split), saved for traceability."""
    rows = []

    # true_gun: full v1 pool, unchanged
    with (_cfg.REPO_ROOT / "data" / "classifier" / "metadata.csv").open() as f:
        for row in csv.DictReader(f):
            if int(row["label"]) == 1:
                rows.append({"crop_path": row["crop_path"], "label": 1, "split": row["split"]})
            elif int(row["label"]) == 0:
                # false_positive v1, still valid
                rows.append({"crop_path": row["crop_path"], "label": 0, "split": row["split"]})

    # new false_positive (conf 0.05-0.10), train + val
    new_fp_csv = _cfg.REPO_ROOT / "data" / "classifier" / "rehead_extended_metadata_new_fp.csv"
    if new_fp_csv.exists():
        with new_fp_csv.open() as f:
            for row in csv.DictReader(f):
                rows.append({"crop_path": row["crop_path"], "label": 0, "split": row["split"]})

    # augmented false_positive (train only)
    aug_csv = _cfg.REPO_ROOT / "data" / "classifier" / "rehead_extended_metadata_augmented.csv"
    if aug_csv.exists():
        with aug_csv.open() as f:
            for row in csv.DictReader(f):
                rows.append({"crop_path": row["crop_path"], "label": 0, "split": row["split"]})

    with COMBINED_MANIFEST.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["crop_path", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)

    counts = {}
    for split in ["train", "val"]:
        counts[split] = {
            "true_gun": sum(1 for r in rows if r["split"] == split and r["label"] == 1),
            "false_positive": sum(1 for r in rows if r["split"] == split and r["label"] == 0),
        }
    print(f"Combined manifest: {len(rows)} rows -> {COMBINED_MANIFEST}")
    print(f"  counts: {counts}")
    return counts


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
    build_combined_manifest()

    train_ds = ReheadCSVDataset(COMBINED_MANIFEST, "train", train_tfm)
    val_ds = ReheadCSVDataset(COMBINED_MANIFEST, "val", val_tfm)
    print(f"Train: {len(train_ds)} crops, Val: {len(val_ds)} crops")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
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

        if val_metrics["loss"] < best_val_loss - 1e-4:
            best_val_loss = val_metrics["loss"]
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOP_PATIENCE:
                stopped_early_at = epoch
                print(
                    f"  -> early stopping (val_loss sans amélioration depuis "
                    f"{EARLY_STOP_PATIENCE} epochs, best_val_loss={best_val_loss:.4f})"
                )
                break

    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(history, indent=2))

    cm = best_metrics["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels([CLASS_NAMES[0], CLASS_NAMES[1]])
    ax.set_yticklabels([CLASS_NAMES[0], CLASS_NAMES[1]])
    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Vérité terrain")
    ax.set_title("Matrice de confusion (best.pt, val, argmax 0.5)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", color="black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    epochs_x = [h["epoch"] for h in history]
    ax.plot(epochs_x, [h["train_loss"] for h in history], label="train_loss")
    ax.plot(epochs_x, [h["val_loss"] for h in history], label="val_loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("v3 : train vs val loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "loss_curve.png", dpi=150)
    plt.close(fig)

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
        "epochs_run": len(history),
        "stopped_early_at": stopped_early_at,
        "class_weights": CLASS_WEIGHTS,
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
