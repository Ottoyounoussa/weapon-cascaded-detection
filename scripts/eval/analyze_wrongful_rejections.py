"""Quantifies the baseline true positives (TP) wrongly rejected by the
Model B verification classifier, on the full test set (2358
frames), config CONFIG-A (baseline conf>=0.25 + classifier @ 0.50, the
selected configuration, see PIPELINE_FINAL_DECISION.md).

Reuses experiments/pipeline_raw_cache.json (baseline conf=0.05 floor +
precomputed Model B classifier probabilities, crops with 20% padding):
no new GPU inference, no retraining.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import json
from pathlib import Path

VIDEO_TEMPORAL_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
CACHE_JSON = VIDEO_TEMPORAL_ROOT / "experiments" / "pipeline_raw_cache.json"
OUT_JSON = VIDEO_TEMPORAL_ROOT / "data" / "wrongful_rejections.json"
OUT_MD = VIDEO_TEMPORAL_ROOT / "docs" / "WRONGFUL_REJECTIONS_ANALYSIS.md"

ENTRY_THRESHOLD = 0.25  # CONFIG-A
CLASSIFIER_DECISION_THRESHOLD = 0.50
CLASS_NAMES = {0: "Handgun", 1: "Machine_Gun"}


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


def match_tp_fp(dets, gt_boxes):
    """Greedy matching by decreasing confidence (IoU>=0.5, same
    class). Returns a list [(cls,box,conf,pfp,is_tp,gt_iou), ...]
    aligned with dets (input order preserved)."""
    order = sorted(range(len(dets)), key=lambda i: -dets[i][2])
    used_gt = [False] * len(gt_boxes)
    result = [None] * len(dets)
    for i in order:
        cls_id, box, conf, pfp = dets[i]
        best_iou, best_j = 0.0, -1
        for j, (gcls, gbox) in enumerate(gt_boxes):
            if used_gt[j] or gcls != cls_id:
                continue
            v = iou(box, gbox)
            if v > best_iou:
                best_iou, best_j = v, j
        is_tp = best_iou >= 0.5
        if is_tp:
            used_gt[best_j] = True
        result[i] = (cls_id, box, conf, pfp, is_tp, best_iou)
    return result


def conf_bin(c):
    if c < 0.50:
        return "0.25-0.50"
    if c < 0.75:
        return "0.50-0.75"
    return "0.75-1.00"


def score_bin(pfp):
    """pfp = P(false_positive); classifier score (true_firearm) = 1-pfp.
    Bins are defined on the classifier score (true_firearm)."""
    score = 1 - pfp
    if score < 0.10:
        return "0.00-0.10"
    if score < 0.30:
        return "0.10-0.30"
    return "0.30-0.50"


def main():
    frames = json.loads(CACHE_JSON.read_text())
    print(f"Loaded {len(frames)} cached frames")

    all_tp = []  # (frame, cls, box, conf, pfp, gt_iou, kept)
    for frame in frames:
        gt_boxes = [(c, tuple(b)) for c, b in frame["gt"]]
        dets = [(c, tuple(b), cf, pfp) for c, b, cf, pfp in frame["dets"] if cf >= ENTRY_THRESHOLD]
        matched = match_tp_fp(dets, gt_boxes)
        for cls_id, box, conf, pfp, is_tp, gt_iou in matched:
            if is_tp:
                classifier_score = 1 - pfp
                kept = classifier_score >= CLASSIFIER_DECISION_THRESHOLD
                all_tp.append({
                    "frame": frame["frame"], "category": frame["category"], "cls": cls_id,
                    "box": list(box), "baseline_conf": conf, "classifier_score": classifier_score,
                    "gt_iou": gt_iou, "kept": kept,
                })

    n_tp_total = len(all_tp)
    rejected = [t for t in all_tp if not t["kept"]]
    n_rejected = len(rejected)
    rejection_rate = n_rejected / n_tp_total if n_tp_total else 0.0

    print(f"TP baseline total: {n_tp_total}, rejected: {n_rejected}, rate: {rejection_rate*100:.2f}%")

    # d) by confidence bin
    conf_bins = ["0.25-0.50", "0.50-0.75", "0.75-1.00"]
    by_conf = {b: {"total": 0, "rejected": 0} for b in conf_bins}
    for t in all_tp:
        b = conf_bin(t["baseline_conf"])
        by_conf[b]["total"] += 1
        if not t["kept"]:
            by_conf[b]["rejected"] += 1

    # e) by class
    by_class = {name: {"total": 0, "rejected": 0} for name in CLASS_NAMES.values()}
    for t in all_tp:
        name = CLASS_NAMES.get(t["cls"], str(t["cls"]))
        by_class[name]["total"] += 1
        if not t["kept"]:
            by_class[name]["rejected"] += 1

    # f) by classifier score bin, on rejected TP only
    score_bins = ["0.00-0.10", "0.10-0.30", "0.30-0.50"]
    by_score = {b: 0 for b in score_bins}
    for t in rejected:
        s = t["classifier_score"]
        if s < 0.10:
            by_score["0.00-0.10"] += 1
        elif s < 0.30:
            by_score["0.10-0.30"] += 1
        else:
            by_score["0.30-0.50"] += 1

    # "concerning cases": high baseline confidence + categorical classifier rejection
    concerning = [t for t in rejected if t["baseline_conf"] >= 0.70 and t["classifier_score"] < 0.10]
    concerning.sort(key=lambda t: -t["baseline_conf"])

    summary = {
        "config": "CONFIG-A (baseline>=0.25 ET classifier ModelB@0.50)",
        "n_tp_total": n_tp_total,
        "n_rejected": n_rejected,
        "rejection_rate": rejection_rate,
        "by_confidence_bin": by_conf,
        "by_class": by_class,
        "by_classifier_score_bin_on_rejected": by_score,
        "n_concerning_cases": len(concerning),
        "concerning_cases": concerning[:20],
    }

    OUT_JSON.write_text(json.dumps({"summary": summary, "all_rejected_tp": rejected}, indent=2))
    print(f"Saved: {OUT_JSON}")

    # --- Report ---
    lines = ["# Analysis of true positives (TP) wrongly rejected by the classifier\n"]
    lines.append(f"Configuration: CONFIG-A (baseline conf>=0.25 AND classifier Model B @ 0.50). "
                 f"Full test set, 2358 frames. TP/FP matching: IoU>=0.5, same class, "
                 f"greedy matching by decreasing confidence.\n")

    lines.append("## Key figures\n")
    lines.append(f"- **Baseline TP total**: {n_tp_total}")
    lines.append(f"- **TP wrongly rejected by the classifier**: {n_rejected}")
    lines.append(f"- **TP rejection rate**: **{rejection_rate*100:.2f}%**\n")

    lines.append("## Distribution by baseline confidence bin\n")
    lines.append("| Confidence bin | TP total | TP rejected | Rejection rate |")
    lines.append("|---|---|---|---|")
    for b in conf_bins:
        d = by_conf[b]
        rate = d["rejected"] / d["total"] * 100 if d["total"] else 0.0
        lines.append(f"| {b} | {d['total']} | {d['rejected']} | {rate:.2f}% |")

    lines.append("\n## Distribution by class\n")
    lines.append("| Class | TP total | TP rejected | Rejection rate |")
    lines.append("|---|---|---|---|")
    for name in CLASS_NAMES.values():
        d = by_class[name]
        rate = d["rejected"] / d["total"] * 100 if d["total"] else 0.0
        lines.append(f"| {name} | {d['total']} | {d['rejected']} | {rate:.2f}% |")

    lines.append("\n## Classifier score distribution over rejected TP\n")
    lines.append("| Classifier score bin (true_firearm) | Number of rejected TP |")
    lines.append("|---|---|")
    for b in score_bins:
        lines.append(f"| {b} | {by_score[b]} |")

    lines.append(f"\n## Concerning cases (baseline confidence >= 0.70 AND classifier score < 0.10)\n")
    lines.append(f"Number of cases: **{len(concerning)}**\n")
    if concerning:
        lines.append("| Frame | Class | Baseline confidence | Classifier score | IoU GT |")
        lines.append("|---|---|---|---|---|")
        for t in concerning[:10]:
            lines.append(f"| {t['frame']} | {CLASS_NAMES.get(t['cls'], t['cls'])} | {t['baseline_conf']:.3f} | {t['classifier_score']:.4f} | {t['gt_iou']:.3f} |")
        if len(concerning) > 10:
            lines.append(f"\n(+{len(concerning) - 10} more cases, see `data/wrongful_rejections.json`)")

    lines.append("\n## Interpretation\n")
    lines.append(
        f"The classifier wrongly rejects {rejection_rate*100:.2f}% of the baseline true positives "
        "(CONFIG-A). This figure is directly consistent with the global recall measured in "
        "Section 5.3: pipeline recall (0.8394-0.8486 depending on the source) vs baseline-only recall "
        "(0.8394 CONFIG-A / 0.877 baseline only, cf. PIPELINE_FINAL_DECISION.md) -- the gap in "
        "global recall observed at the aggregate level is directly explained by this TP rejection rate "
        "measured here at the detection level. It is not an unexpected side effect but the "
        "direct and expected expression of the already documented trade-off (FP-R reduction vs cost "
        "in recall).\n"
    )
    rate_low = by_conf["0.25-0.50"]["rejected"] / by_conf["0.25-0.50"]["total"] * 100 if by_conf["0.25-0.50"]["total"] else 0.0
    rate_high = by_conf["0.75-1.00"]["rejected"] / by_conf["0.75-1.00"]["total"] * 100 if by_conf["0.75-1.00"]["total"] else 0.0
    lines.append(
        f"The rejection rate DECREASES with baseline confidence ({rate_low:.1f}% in 0.25-0.50 vs "
        f"{rate_high:.1f}% in 0.75-1.00): the classifier is therefore not fully independent of the "
        "baseline confidence; proportionally, it corroborates high-confidence detections more often. "
        "That said, in ABSOLUTE terms, most rejected TP (49 of 65, i.e. "
        f"{by_conf['0.75-1.00']['rejected']/n_rejected*100:.1f}%) fall in the highest confidence bin "
        "(>=0.75), simply because this bin holds the vast majority of TP "
        "(1189 of 1319). This absolute number is the most concerning one: "
        f"{by_conf['0.75-1.00']['rejected']} cases where the baseline was highly confident and correct, "
        "but the classifier nevertheless rejected the detection."
    )
    lines.append(
        "\nIs the classifier too aggressive? The global TP rejection rate "
        f"({rejection_rate*100:.2f}%) must be weighed against the gain obtained: FP-R reduction on "
        "confusion_sans_arme of -64.3% (5.94% -> 2.12%, cf. PIPELINE_FINAL_DECISION.md). The "
        "trade-off is real but not necessarily disqualifying -- it depends on the relative cost "
        "assigned to a missed FP vs a rejected TP in the target operational context (a missed alert "
        "on a real firearm may have a very different cost from a false alarm on a "
        "phone, depending on the deployment context -- this document cannot make that judgement "
        "on behalf of the system's end user)."
    )

    lines.append("\n## Operational recommendation\n")
    lines.append(
        "A more conservative classifier decision threshold than 0.50 (e.g. 0.30, accepting "
        "more crops as true_firearm) would mechanically reduce the TP rejection rate, at the cost "
        "of a lower FP recall (cf. the threshold sweep already documented for v2 in "
        "`optimal_threshold.json` -- this trade-off was explored for an earlier version of the "
        "classifier and has not yet been re-evaluated for Model B specifically). Re-tuning the "
        "threshold for Model B, or introducing an asymmetric operating mode (a different threshold "
        "per class or per baseline confidence, e.g. never rejecting a TP with baseline confidence "
        ">=0.75), are concrete options to quantify before any decision -- they are not "
        "quantified in this analysis, whose scope is quantification, not re-optimisation."
    )

    OUT_MD.write_text("\n".join(lines))
    print(f"Report: {OUT_MD}")


if __name__ == "__main__":
    main()
