"""Generates 6 representative qualitative examples from the test set (SUCCESS,
PRESERVED, FAILURE classifier recall, FAILURE baseline recall), with a
2-panel visualization (baseline vs pipeline) per example, assembled into a
3x4 grid (6 examples x 2 panels)."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image
from matplotlib.patches import Rectangle
from torchvision import models, transforms
from ultralytics import YOLO

VIDEO_TEMPORAL_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
CROSS_DOMAIN_ROOT = _cfg.CROSS_DOMAIN_ROOT

BASELINE_WEIGHTS = VIDEO_TEMPORAL_ROOT / "experiments" / "baseline_targeted_v1" / "weights" / "best.pt"
CLASSIFIER_WEIGHTS = CROSS_DOMAIN_ROOT / "experiments" / "rehead_ensemble" / "model_b" / "best.pt"
TEST_IMAGES = VIDEO_TEMPORAL_ROOT / "datasets" / "processed_targeted" / "test" / "images"
TEST_LABELS = VIDEO_TEMPORAL_ROOT / "datasets" / "processed_targeted" / "test" / "labels"
MANIFEST_CATEGORIES = VIDEO_TEMPORAL_ROOT / "datasets" / "processed_targeted" / "selection_manifest.csv"

OUT_DIR = VIDEO_TEMPORAL_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PNG = OUT_DIR / "qualitative_examples.png"

CONF_INFERENCE = 0.05
IOU_MATCH = 0.5
CLASSIFIER_DECISION_THRESHOLD = 0.50
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAMES = {0: "Handgun", 1: "Machine_Gun"}


def yolo_to_xyxy(cx, cy, w, h, img_w, img_h):
    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h
    return x1, y1, x2, y2


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def load_gt(label_path, img_w, img_h):
    boxes = []
    if label_path.exists() and label_path.stat().st_size > 0:
        for line in label_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cls_id, cx, cy, w, h = int(parts[0]), *(float(p) for p in parts[1:])
            boxes.append((cls_id, yolo_to_xyxy(cx, cy, w, h, img_w, img_h)))
    return boxes


def pad_and_clip(box, img_w, img_h, pad_frac=0.20):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    px, py = w * pad_frac, h * pad_frac
    return (max(0, x1 - px), max(0, y1 - py), min(img_w, x2 + px), min(img_h, y2 + py))


def match_detections(dets, gt_boxes):
    """Returns for each det (cls,box,conf) whether TP (True) or FP (False), IoU>=0.5 same class, greedy by conf desc."""
    used = [False] * len(gt_boxes)
    order = sorted(range(len(dets)), key=lambda i: -dets[i][2])
    is_tp = [False] * len(dets)
    for i in order:
        cls_id, box, conf = dets[i]
        best_iou, best_j = 0.0, -1
        for j, (gcls, gbox) in enumerate(gt_boxes):
            if used[j] or gcls != cls_id:
                continue
            v = iou(box, gbox)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= IOU_MATCH:
            used[best_j] = True
            is_tp[i] = True
    return is_tp


def load_classifier():
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, 2))
    model.load_state_dict(torch.load(CLASSIFIER_WEIGHTS, map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()
    return model


clf_tfm = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def classify(classifier, crops):
    if not crops:
        return []
    batch = torch.stack([clf_tfm(c) for c in crops]).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(classifier(batch), dim=1)
    return probs[:, 0].cpu().tolist()


def draw_panel(ax, img, dets, colors, title):
    ax.imshow(img)
    for (cls_id, box, conf), color in zip(dets, colors):
        x1, y1, x2, y2 = box
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.5, edgecolor=color, facecolor="none"))
        ax.text(x1, max(0, y1 - 5), f"{CLASS_NAMES.get(cls_id,'?')} {conf:.2f}", color=color,
                fontsize=8, fontweight="bold", bbox=dict(facecolor="white", alpha=0.6, pad=0.5))
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def main():
    categories = {}
    with MANIFEST_CATEGORIES.open() as f:
        for row in csv.DictReader(f):
            categories[Path(row["frame_path"]).name] = row["category"]

    yolo_model = YOLO(str(BASELINE_WEIGHTS))
    classifier = load_classifier()

    img_paths = sorted(TEST_IMAGES.glob("*.jpg"))

    examples = {"SUCCESS": [], "PRESERVED": [], "FAILURE_classifier": [], "FAILURE_baseline": []}
    quotas = {"SUCCESS": 2, "PRESERVED": 2, "FAILURE_classifier": 1, "FAILURE_baseline": 1}

    for img_path in img_paths:
        if all(len(examples[k]) >= quotas[k] for k in quotas):
            break

        result = yolo_model.predict(str(img_path), conf=CONF_INFERENCE, device=0, verbose=False, save=False)[0]
        img_w, img_h = result.orig_shape[1], result.orig_shape[0]
        label_path = TEST_LABELS / (img_path.stem + ".txt")
        gt_boxes = load_gt(label_path, img_w, img_h)

        dets = []
        for box in result.boxes:
            cls_id = int(box.cls.item())
            conf_ = float(box.conf.item())
            xyxy = tuple(box.xyxy[0].tolist())
            dets.append((cls_id, xyxy, conf_))

        if not dets and not gt_boxes:
            continue

        # FAILURE_baseline: GT present, baseline finds nothing
        if len(examples["FAILURE_baseline"]) < quotas["FAILURE_baseline"] and gt_boxes and not dets:
            examples["FAILURE_baseline"].append(
                {"img_path": img_path, "img_w": img_w, "img_h": img_h, "gt_boxes": gt_boxes,
                 "baseline_dets": [], "pipeline_dets": [], "baseline_colors": [], "pipeline_colors": []}
            )
            continue

        if not dets:
            continue

        is_tp = match_detections(dets, gt_boxes)

        pil_img = Image.open(img_path).convert("RGB")
        crops = []
        for cls_id, box, conf_ in dets:
            px1, py1, px2, py2 = pad_and_clip(box, img_w, img_h)
            crops.append(pil_img.crop((px1, py1, px2, py2)))
        probs_fp = classify(classifier, crops)
        kept = [p < CLASSIFIER_DECISION_THRESHOLD for p in probs_fp]

        baseline_colors = ["#2CA02C" if tp else "#D62728" for tp in is_tp]  # green TP, red FP
        pipeline_dets = [d for d, k in zip(dets, kept) if k]
        pipeline_is_tp = [tp for tp, k in zip(is_tp, kept) if k]
        pipeline_colors = ["#2CA02C" if tp else "#D62728" for tp in pipeline_is_tp]

        record = {
            "img_path": img_path, "img_w": img_w, "img_h": img_h, "gt_boxes": gt_boxes,
            "baseline_dets": dets, "pipeline_dets": pipeline_dets,
            "baseline_colors": baseline_colors, "pipeline_colors": pipeline_colors,
        }

        # SUCCESS: baseline has >=1 FP, pipeline removes all FPs from this frame
        n_fp_baseline = sum(1 for tp in is_tp if not tp)
        n_fp_pipeline = sum(1 for tp in pipeline_is_tp if not tp)
        if len(examples["SUCCESS"]) < quotas["SUCCESS"] and n_fp_baseline > 0 and n_fp_pipeline == 0:
            examples["SUCCESS"].append(record)
            continue

        # PRESERVED: baseline all TP (>=1), pipeline keeps them all
        n_tp_baseline = sum(1 for tp in is_tp if tp)
        n_tp_pipeline = sum(1 for tp in pipeline_is_tp if tp)
        if (len(examples["PRESERVED"]) < quotas["PRESERVED"] and n_fp_baseline == 0
                and n_tp_baseline >= 1 and n_tp_pipeline == n_tp_baseline):
            examples["PRESERVED"].append(record)
            continue

        # FAILURE_classifier: baseline has a TP, pipeline erroneously removes it (recall loss)
        if len(examples["FAILURE_classifier"]) < quotas["FAILURE_classifier"] and n_tp_baseline >= 1 and n_tp_pipeline < n_tp_baseline:
            examples["FAILURE_classifier"].append(record)
            continue

    print("Examples found:", {k: len(v) for k, v in examples.items()})

    all_examples = []
    for key in ["SUCCESS", "PRESERVED", "FAILURE_classifier", "FAILURE_baseline"]:
        for ex in examples[key]:
            all_examples.append((key, ex))

    n = len(all_examples)
    fig, axes = plt.subplots(n, 2, figsize=(11, 4.2 * n))
    if n == 1:
        axes = [axes]
    for row_idx, (label, ex) in enumerate(all_examples):
        img = Image.open(ex["img_path"]).convert("RGB")
        ax_left, ax_right = axes[row_idx]
        draw_panel(ax_left, img, ex["baseline_dets"], ex["baseline_colors"], f"[{label}] Baseline")
        draw_panel(ax_right, img, ex["pipeline_dets"], ex["pipeline_colors"], f"[{label}] Pipeline (post-classifier)")

    fig.suptitle("Exemples qualitatifs : baseline vs pipeline (vert = TP, rouge = FP)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
