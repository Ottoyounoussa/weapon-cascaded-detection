"""Baseline confidence-threshold sweep against CONFIG-A and CONFIG-A-Conservative.

Reads results/in_domain/pipeline_raw_cache.json and results/cross_domain/crossdomain_raw_cache.json
(no inference) and writes results/statistics/baseline_sweep.json.

Thresholds: 0.25, then 0.26 to 0.74 in steps of 0.02, then 0.75.
For each system: false-alarm frames per test category, mean FP-R over the four categories,
recall and mAP50 (Ultralytics ap_per_class, same matching as scripts/eval/definitive_comparison_q2.py),
recall over ground-truth boxes at IoU 0.5, number of kept detections, and AI Weapons false-alarm images.

Usage: python scripts/baseline_sweep.py [--out results/statistics/baseline_sweep.json]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
import definitive_comparison_q2 as q  # noqa: E402

CONFIGS = {
    "CONFIG-A": lambda cf, p: cf >= 0.25 and p < 0.50,
    "Conservative": lambda cf, p: cf >= 0.25 and (cf >= 0.75 or p < 0.50),
}
THRESHOLDS = [0.25] + [round(0.26 + 0.02 * k, 2) for k in range(25)] + [0.75]


def evaluate(frames, xd, keep):
    fp = {c: [0, 0] for c in q.CATEGORIES}
    preds, targets = [], []
    n_gt = n_matched = n_det = 0
    for i, f in enumerate(frames):
        gt = [(c, tuple(b)) for c, b in f["gt"]]
        for c, b in gt:
            targets.append((i, c, b))
        p = [(c, tuple(b), cf) for c, b, cf, pfp in f["dets"] if keep(cf, pfp)]
        n_det += len(p)
        for c, b, cf in p:
            preds.append((i, c, b, cf))
        if f["category"] in fp:
            fp[f["category"]][0] += 1
            fp[f["category"]][1] += q.match_and_count_fp(p, gt) > 0
        used = [False] * len(gt)
        for c, b, cf in p:
            best, bj = 0.0, -1
            for j, (gc, gb) in enumerate(gt):
                if used[j] or gc != c:
                    continue
                v = q.iou(b, gb)
                if v > best:
                    best, bj = v, j
            if best >= 0.5:
                used[bj] = True
        n_gt += len(gt)
        n_matched += sum(used)
    m = q.compute_map(preds, targets)
    rates = {c: fp[c][1] / fp[c][0] for c in q.CATEGORIES}
    return {
        "fp_frames": {c: fp[c][1] for c in q.CATEGORIES},
        "n_frames": {c: fp[c][0] for c in q.CATEGORIES},
        "mean_fpr_pct": 100 * sum(rates.values()) / len(rates),
        "recall": m["recall"],
        "recall_gt_iou50": n_matched / n_gt,
        "map50": m["map50"],
        "n_detections": n_det,
        "ai_weapons_false_alarm_images": sum(any(keep(d[2], d[3]) for d in im["dets"]) for im in xd),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "statistics" / "baseline_sweep.json"))
    args = ap.parse_args()
    frames = json.loads((ROOT / "results/in_domain/pipeline_raw_cache.json").read_text())
    xd = json.loads((ROOT / "results/cross_domain/crossdomain_raw_cache.json").read_text())
    systems = dict(CONFIGS)
    for t in THRESHOLDS:
        systems[f"baseline@{t:.2f}"] = (lambda t: lambda cf, p: cf >= t)(t)
    res = {name: evaluate(frames, xd, keep) for name, keep in systems.items()}
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"{'system':<15}{'CSG':>5}{'meanFPR%':>10}{'recall':>9}{'mAP50':>8}{'dets':>6}{'AIW':>5}")
    for name, r in res.items():
        print(f"{name:<15}{r['fp_frames']['confusion_sans_arme']:>5}{r['mean_fpr_pct']:>10.3f}"
              f"{r['recall']:>9.4f}{r['map50']:>8.4f}{r['n_detections']:>6}{r['ai_weapons_false_alarm_images']:>5}")


if __name__ == "__main__":
    main()
