"""Intervalles de confiance a 95% (bootstrap, 1000 echantillons, seed=42)
recalcules avec CONFIG-A (baseline conf>=0.25 ET classifier Model B @ 0.50),
la configuration retenue suite a l'investigation PIPELINE_FINAL_DECISION.md.
Remplace CONFIDENCE_INTERVALS.md (calcule par erreur avec CONFIG-B).

Reutilise les caches existants (aucune nouvelle inference GPU, aucun
retrain) :
- experiments/pipeline_raw_cache.json (test set in-domain, baseline Model B
  a conf=0.05 floor + probabilites classifier deja calculees)
- experiments/crossdomain_ai_weapons_model_b_per_image.csv (AI Weapons,
  deja calcule avec CONFIG-A : colonnes pipeline_hit@thr = cf>=thr ET
  classifier, confirme dans PIPELINE_DEFINITIONS_AUDIT.md)

Test de significativite : une difference baseline vs pipeline est
consideree statistiquement significative a 95% si les intervalles de
confiance ne se chevauchent PAS.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from ultralytics.utils.metrics import ap_per_class, box_iou

VIDEO_TEMPORAL_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
CACHE_JSON = VIDEO_TEMPORAL_ROOT / "experiments" / "pipeline_raw_cache.json"
CROSSDOMAIN_CSV = VIDEO_TEMPORAL_ROOT / "experiments" / "crossdomain_ai_weapons_model_b_per_image.csv"

OUT_MD = VIDEO_TEMPORAL_ROOT / "docs" / "CONFIDENCE_INTERVALS_CONFIG_A.md"
OUT_JSON = VIDEO_TEMPORAL_ROOT / "data" / "ci_metrics_config_a.json"

N_BOOTSTRAP = 1000
SEED = 42
CATEGORIES = ["confusion_sans_arme", "confusion_pure", "armes_propres", "background_pur"]
CLASSIFIER_DECISION_THRESHOLD = 0.50
ENTRY_THRESHOLD = 0.25  # CONFIG-A
IOU_THRESHOLDS_MAP = np.linspace(0.5, 0.95, 10)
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


def match_and_count_fp(preds, gt_boxes):
    used_gt = [False] * len(gt_boxes)
    n_fp = 0
    for cls_id, box, conf in preds:
        best_iou, best_j = 0.0, -1
        for j, (gcls, gbox) in enumerate(gt_boxes):
            if used_gt[j] or gcls != cls_id:
                continue
            v = iou(box, gbox)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= 0.5:
            used_gt[best_j] = True
        else:
            n_fp += 1
    return n_fp


def compute_map_for_indices(frames, indices, is_pipeline):
    all_preds, all_targets = [], []
    for new_idx, orig_idx in enumerate(indices):
        frame = frames[orig_idx]
        for c, b in frame["gt"]:
            all_targets.append((new_idx, c, tuple(b)))
        for c, b, cf, pfp in frame["dets"]:
            if is_pipeline:
                if cf >= ENTRY_THRESHOLD and pfp < CLASSIFIER_DECISION_THRESHOLD:
                    all_preds.append((new_idx, c, tuple(b), cf))
            else:
                if cf >= ENTRY_THRESHOLD:
                    all_preds.append((new_idx, c, tuple(b), cf))

    if not all_preds:
        return {"map50": 0.0, "map": 0.0, "precision": 0.0, "recall": 0.0}

    by_image_gt = defaultdict(list)
    for img_idx, cls_id, box in all_targets:
        by_image_gt[img_idx].append((cls_id, box))
    preds_sorted = sorted(all_preds, key=lambda p: -p[3])
    n = len(preds_sorted)
    tp = np.zeros((n, len(IOU_THRESHOLDS_MAP)), dtype=bool)
    conf = np.array([p[3] for p in preds_sorted])
    pred_cls = np.array([p[1] for p in preds_sorted])
    target_cls = np.array([t[1] for t in all_targets]) if all_targets else np.array([])
    used_matrix = {k: np.zeros((len(v), len(IOU_THRESHOLDS_MAP)), dtype=bool) for k, v in by_image_gt.items()}
    for i, (img_idx, cls_id, box, c) in enumerate(preds_sorted):
        gts = by_image_gt.get(img_idx, [])
        if not gts:
            continue
        gt_boxes_t = torch.tensor([g[1] for g in gts], dtype=torch.float32)
        pred_box_t = torch.tensor([box], dtype=torch.float32)
        ious = box_iou(pred_box_t, gt_boxes_t).numpy()[0]
        cls_mask = np.array([g[0] == cls_id for g in gts])
        ious = np.where(cls_mask, ious, -1.0)
        for t_idx, thr in enumerate(IOU_THRESHOLDS_MAP):
            valid = (ious >= thr) & (~used_matrix[img_idx][:, t_idx])
            if valid.any():
                j = int(np.argmax(np.where(valid, ious, -1)))
                used_matrix[img_idx][j, t_idx] = True
                tp[i, t_idx] = True
    if len(target_cls) == 0:
        return {"map50": 0.0, "map": 0.0, "precision": 0.0, "recall": 0.0}
    results = ap_per_class(tp, conf, pred_cls, target_cls, names=CLASS_NAMES)
    tp_c, fp_c, p_c, r_c, f1_c, ap_c, unique_classes = results[:7]
    map50 = float(ap_c[:, 0].mean()) if len(ap_c) else 0.0
    map5095 = float(ap_c.mean()) if len(ap_c) else 0.0
    return {"map50": map50, "map": map5095,
            "precision": float(p_c.mean()) if len(p_c) else 0.0,
            "recall": float(r_c.mean()) if len(r_c) else 0.0}


def fpr_frame(frame, report_thr, is_pipeline):
    gt_boxes = [(c, tuple(b)) for c, b in frame["gt"]]
    if is_pipeline:
        preds = [(c, tuple(b), cf) for c, b, cf, pfp in frame["dets"]
                 if cf >= report_thr and cf >= ENTRY_THRESHOLD and pfp < CLASSIFIER_DECISION_THRESHOLD]
    else:
        preds = [(c, tuple(b), cf) for c, b, cf, pfp in frame["dets"] if cf >= report_thr]
    return 1 if match_and_count_fp(preds, gt_boxes) > 0 else 0


def bootstrap_in_domain(frames, is_pipeline):
    rng = random.Random(SEED)
    n = len(frames)
    by_cat_indices = {cat: [i for i, f in enumerate(frames) if f["category"] == cat] for cat in CATEGORIES}

    fpr_samples = {cat: {str(thr): [] for thr in [0.25, 0.10, 0.05]} for cat in CATEGORIES}
    map50_samples, map_samples, prec_samples, recall_samples = [], [], [], []

    for b in range(N_BOOTSTRAP):
        for cat in CATEGORIES:
            idx_pool = by_cat_indices[cat]
            if not idx_pool:
                continue
            sample_idx = [rng.choice(idx_pool) for _ in range(len(idx_pool))]
            for thr in [0.25, 0.10, 0.05]:
                n_with_fp = sum(fpr_frame(frames[i], thr, is_pipeline) for i in sample_idx)
                fpr_samples[cat][str(thr)].append(n_with_fp / len(sample_idx))

        sample_indices_global = [rng.randrange(n) for _ in range(n)]
        m = compute_map_for_indices(frames, sample_indices_global, is_pipeline)
        map50_samples.append(m["map50"])
        map_samples.append(m["map"])
        prec_samples.append(m["precision"])
        recall_samples.append(m["recall"])

    def ci(values):
        arr = np.array(values)
        return float(np.mean(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    result = {"fpr_by_category": {}, "global": {}}
    for cat in CATEGORIES:
        result["fpr_by_category"][cat] = {}
        for thr in [0.25, 0.10, 0.05]:
            mean_v, lo, hi = ci(fpr_samples[cat][str(thr)])
            result["fpr_by_category"][cat][str(thr)] = {"mean": mean_v, "ci95_low": lo, "ci95_high": hi}
    for name, samples in [("map50", map50_samples), ("map5095", map_samples), ("precision", prec_samples), ("recall", recall_samples)]:
        mean_v, lo, hi = ci(samples)
        result["global"][name] = {"mean": mean_v, "ci95_low": lo, "ci95_high": hi}
    return result


def bootstrap_cross_domain():
    rows = []
    with CROSSDOMAIN_CSV.open() as f:
        for row in csv.DictReader(f):
            rows.append(row)
    n = len(rows)
    rng = random.Random(SEED)

    thresholds = ["0.25", "0.1", "0.05"]
    samples_pipeline = {thr: [] for thr in thresholds}
    samples_baseline = {thr: [] for thr in thresholds}
    airsoft_idx = [i for i, r in enumerate(rows) if r["ai_weapons_class"] == "Airsoft Gun"]
    toy_idx = [i for i, r in enumerate(rows) if r["ai_weapons_class"] == "Toy Gun"]
    samples_airsoft = {thr: [] for thr in thresholds}
    samples_toy = {thr: [] for thr in thresholds}

    for b in range(N_BOOTSTRAP):
        sample_idx = [rng.randrange(n) for _ in range(n)]
        sample_airsoft_idx = [rng.choice(airsoft_idx) for _ in range(len(airsoft_idx))]
        sample_toy_idx = [rng.choice(toy_idx) for _ in range(len(toy_idx))]
        for thr in thresholds:
            hits_p = sum(1 for i in sample_idx if rows[i][f"pipeline_hit@{thr}"] == "True")
            hits_b = sum(1 for i in sample_idx if rows[i][f"baseline_hit@{thr}"] == "True")
            samples_pipeline[thr].append(hits_p / n)
            samples_baseline[thr].append(hits_b / n)
            samples_airsoft[thr].append(sum(1 for i in sample_airsoft_idx if rows[i][f"pipeline_hit@{thr}"] == "True") / len(sample_airsoft_idx))
            samples_toy[thr].append(sum(1 for i in sample_toy_idx if rows[i][f"pipeline_hit@{thr}"] == "True") / len(sample_toy_idx))

    def ci(values):
        arr = np.array(values)
        return {"mean": float(np.mean(arr)), "ci95_low": float(np.percentile(arr, 2.5)), "ci95_high": float(np.percentile(arr, 97.5))}

    result = {"pipeline": {}, "baseline": {}, "airsoft_pipeline": {}, "toy_pipeline": {}}
    for thr in thresholds:
        result["pipeline"][thr] = ci(samples_pipeline[thr])
        result["baseline"][thr] = ci(samples_baseline[thr])
        result["airsoft_pipeline"][thr] = ci(samples_airsoft[thr])
        result["toy_pipeline"][thr] = ci(samples_toy[thr])
    return result


def overlap(ci1_low, ci1_high, ci2_low, ci2_high):
    return not (ci1_high < ci2_low or ci2_high < ci1_low)


def main():
    frames = json.loads(CACHE_JSON.read_text())
    print(f"Loaded {len(frames)} cached frames (in-domain test set)")

    print(f"Bootstrapping in-domain PIPELINE CONFIG-A ({N_BOOTSTRAP} samples)...")
    pipeline_id = bootstrap_in_domain(frames, is_pipeline=True)
    print(f"Bootstrapping in-domain BASELINE ({N_BOOTSTRAP} samples)...")
    baseline_id = bootstrap_in_domain(frames, is_pipeline=False)

    print(f"Bootstrapping cross-domain ({N_BOOTSTRAP} samples)...")
    cross_domain = bootstrap_cross_domain()

    all_results = {
        "config": "CONFIG-A (baseline>=0.25 ET classifier ModelB@0.50)",
        "in_domain": {"pipeline": pipeline_id, "baseline": baseline_id},
        "cross_domain_ai_weapons": cross_domain,
        "n_bootstrap": N_BOOTSTRAP, "seed": SEED,
    }
    OUT_JSON.write_text(json.dumps(all_results, indent=2))
    print(f"JSON: {OUT_JSON}")

    lines = ["# Intervalles de confiance a 95% - CONFIG-A (bootstrap, 1000 echantillons)\n"]
    lines.append(f"Configuration : baseline conf>=0.25 ET classifier Model B (seuil de decision 0.50). "
                 f"Remplace CONFIDENCE_INTERVALS.md, calcule par erreur avec CONFIG-B (baseline>=0.10). "
                 f"Methode : bootstrap avec remplacement, {N_BOOTSTRAP} echantillons, seed={SEED}. "
                 "Significativite : une difference baseline vs pipeline est consideree statistiquement "
                 "significative a 95% si les IC95% ne se chevauchent PAS.\n")

    lines.append("## FP-R par categorie @0.25, in-domain (test set, 2358 frames)\n")
    lines.append("| Categorie | Baseline (moyenne, IC95%) | Pipeline CONFIG-A (moyenne, IC95%) | Difference significative ? |")
    lines.append("|---|---|---|---|")
    for cat in CATEGORIES:
        b = baseline_id["fpr_by_category"][cat]["0.25"]
        p = pipeline_id["fpr_by_category"][cat]["0.25"]
        sig = not overlap(b["ci95_low"], b["ci95_high"], p["ci95_low"], p["ci95_high"])
        lines.append(
            f"| {cat} | {b['mean']*100:.2f}% [{b['ci95_low']*100:.2f}%, {b['ci95_high']*100:.2f}%] "
            f"| {p['mean']*100:.2f}% [{p['ci95_low']*100:.2f}%, {p['ci95_high']*100:.2f}%] "
            f"| {'**Oui**' if sig else 'Non'} |"
        )

    lines.append("\n## FP-R par categorie, tous seuils (@0.25/@0.10/@0.05), pipeline CONFIG-A seul\n")
    lines.append("| Categorie | @0.25 | @0.10 | @0.05 |")
    lines.append("|---|---|---|---|")
    for cat in CATEGORIES:
        row = [cat]
        for thr in ["0.25", "0.1", "0.05"]:
            d = pipeline_id["fpr_by_category"][cat][thr]
            row.append(f"{d['mean']*100:.2f}% [{d['ci95_low']*100:.2f}%, {d['ci95_high']*100:.2f}%]")
        lines.append("| " + " | ".join(row) + " |")

    lines.append("\n## Metriques globales, in-domain\n")
    lines.append("| Metrique | Baseline (moyenne, IC95%) | Pipeline CONFIG-A (moyenne, IC95%) | Difference significative ? |")
    lines.append("|---|---|---|---|")
    for name, label in [("map50", "mAP50"), ("map5095", "mAP50-95"), ("precision", "Precision"), ("recall", "Recall")]:
        b = baseline_id["global"][name]
        p = pipeline_id["global"][name]
        sig = not overlap(b["ci95_low"], b["ci95_high"], p["ci95_low"], p["ci95_high"])
        lines.append(f"| {label} | {b['mean']:.4f} [{b['ci95_low']:.4f}, {b['ci95_high']:.4f}] "
                      f"| {p['mean']:.4f} [{p['ci95_low']:.4f}, {p['ci95_high']:.4f}] "
                      f"| {'**Oui**' if sig else 'Non'} |")

    lines.append("\n## Cross-domain (AI Weapons, 256 images), baseline vs pipeline CONFIG-A\n")
    lines.append("| Seuil | Baseline (moyenne, IC95%) | Pipeline CONFIG-A (moyenne, IC95%) | Difference significative ? |")
    lines.append("|---|---|---|---|")
    for thr, label in [("0.25", "0.25"), ("0.1", "0.10"), ("0.05", "0.05")]:
        b = cross_domain["baseline"][thr]
        p = cross_domain["pipeline"][thr]
        sig = not overlap(b["ci95_low"], b["ci95_high"], p["ci95_low"], p["ci95_high"])
        lines.append(f"| @{label} | {b['mean']*100:.2f}% [{b['ci95_low']*100:.2f}%, {b['ci95_high']*100:.2f}%] "
                      f"| {p['mean']*100:.2f}% [{p['ci95_low']*100:.2f}%, {p['ci95_high']*100:.2f}%] "
                      f"| {'**Oui**' if sig else 'Non'} |")

    lines.append("\n## Cross-domain, stratification Airsoft vs Toy Gun, pipeline CONFIG-A\n")
    lines.append("| Type | @0.25 | @0.10 | @0.05 |")
    lines.append("|---|---|---|---|")
    for key, label in [("airsoft_pipeline", "Airsoft Gun"), ("toy_pipeline", "Toy Gun")]:
        row = [label]
        for thr in ["0.25", "0.1", "0.05"]:
            d = cross_domain[key][thr]
            row.append(f"{d['mean']*100:.2f}% [{d['ci95_low']*100:.2f}%, {d['ci95_high']*100:.2f}%]")
        lines.append("| " + " | ".join(row) + " |")

    lines.append("\n## Note sur la significativite\n")
    lines.append(
        "Les tests de significativite ci-dessus sont bases sur le non-chevauchement des IC95%, "
        "un critere conservateur (equivalent approximatif a un test a un seuil plus strict que 0.05 "
        "pour deux echantillons independants). Une non-significativite ne signifie pas absence d'effet, "
        "seulement que l'incertitude d'echantillonnage ne permet pas de l'affirmer avec ce critere."
    )

    OUT_MD.write_text("\n".join(lines))
    print(f"Report: {OUT_MD}")


if __name__ == "__main__":
    main()
