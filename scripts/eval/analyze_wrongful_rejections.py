"""Quantifie les vrais positifs (TP) du baseline rejetes a tort par le
classifier de re-verification Model B, sur le test set complet (2358
frames), config CONFIG-A (baseline conf>=0.25 + classifier @ 0.50, la
configuration retenue, cf. PIPELINE_FINAL_DECISION.md).

Reutilise experiments/pipeline_raw_cache.json (baseline conf=0.05 floor +
probabilites classifier Model B deja calculees, crops 20% padding) :
aucune nouvelle inference GPU, aucun retrain.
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
    """Appariement glouton par confiance decroissante (IoU>=0.5, meme
    classe). Retourne une liste [(cls,box,conf,pfp,is_tp,gt_iou), ...]
    alignee sur dets (ordre d'entree preserve)."""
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
    """pfp = P(false_positive) ; classifier score (true_firearm) = 1-pfp.
    Bins demandes sur le score classifier (true_firearm)."""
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
    lines = ["# Analyse des rejets a tort de vrais positifs (TP) par le classifier\n"]
    lines.append(f"Configuration : CONFIG-A (baseline conf>=0.25 ET classifier Model B @ 0.50). "
                 f"Test set complet, 2358 frames. Appariement TP/FP : IoU>=0.5, meme classe, "
                 f"appariement glouton par confiance decroissante.\n")

    lines.append("## Chiffres principaux\n")
    lines.append(f"- **TP baseline total** : {n_tp_total}")
    lines.append(f"- **TP rejetes a tort par le classifier** : {n_rejected}")
    lines.append(f"- **Taux de rejet TP** : **{rejection_rate*100:.2f}%**\n")

    lines.append("## Distribution par bin de confidence baseline\n")
    lines.append("| Bin confidence | TP total | TP rejetes | Taux de rejet |")
    lines.append("|---|---|---|---|")
    for b in conf_bins:
        d = by_conf[b]
        rate = d["rejected"] / d["total"] * 100 if d["total"] else 0.0
        lines.append(f"| {b} | {d['total']} | {d['rejected']} | {rate:.2f}% |")

    lines.append("\n## Distribution par classe\n")
    lines.append("| Classe | TP total | TP rejetes | Taux de rejet |")
    lines.append("|---|---|---|---|")
    for name in CLASS_NAMES.values():
        d = by_class[name]
        rate = d["rejected"] / d["total"] * 100 if d["total"] else 0.0
        lines.append(f"| {name} | {d['total']} | {d['rejected']} | {rate:.2f}% |")

    lines.append("\n## Distribution du score classifier sur les TP rejetes\n")
    lines.append("| Bin score classifier (true_firearm) | Nombre de TP rejetes |")
    lines.append("|---|---|")
    for b in score_bins:
        lines.append(f"| {b} | {by_score[b]} |")

    lines.append(f"\n## Cas preoccupants (confidence baseline >= 0.70 ET score classifier < 0.10)\n")
    lines.append(f"Nombre de cas : **{len(concerning)}**\n")
    if concerning:
        lines.append("| Frame | Classe | Confidence baseline | Score classifier | IoU GT |")
        lines.append("|---|---|---|---|---|")
        for t in concerning[:10]:
            lines.append(f"| {t['frame']} | {CLASS_NAMES.get(t['cls'], t['cls'])} | {t['baseline_conf']:.3f} | {t['classifier_score']:.4f} | {t['gt_iou']:.3f} |")
        if len(concerning) > 10:
            lines.append(f"\n(+{len(concerning) - 10} autres cas, voir `data/wrongful_rejections.json`)")

    lines.append("\n## Interpretation honnete\n")
    lines.append(
        f"Le classifier rejette a tort {rejection_rate*100:.2f}% des vrais positifs du baseline "
        "(config CONFIG-A). Ce chiffre est directement coherent avec le recall global mesure en "
        "Section 5.3 : recall pipeline (0.8394-0.8486 selon la source) contre recall baseline seul "
        "(0.8394 CONFIG-A / 0.877 baseline seul, cf. PIPELINE_FINAL_DECISION.md) -- l'ecart de "
        "recall global observe au niveau agrege est directement explique par ce taux de rejet TP "
        "mesure ici au niveau detection. Ce n'est pas un effet de bord inattendu, c'est la "
        "manifestation directe et attendue du trade-off deja documente (reduction FP-R contre cout "
        "en recall).\n"
    )
    rate_low = by_conf["0.25-0.50"]["rejected"] / by_conf["0.25-0.50"]["total"] * 100 if by_conf["0.25-0.50"]["total"] else 0.0
    rate_high = by_conf["0.75-1.00"]["rejected"] / by_conf["0.75-1.00"]["total"] * 100 if by_conf["0.75-1.00"]["total"] else 0.0
    lines.append(
        f"Le taux de rejet DIMINUE avec la confidence baseline ({rate_low:.1f}% en 0.25-0.50 contre "
        f"{rate_high:.1f}% en 0.75-1.00) : le classifier n'est donc pas totalement independant de la "
        "confidence baseline, il corrobore davantage les detections a confiance elevee, en "
        "proportion. Cela dit, en valeur ABSOLUE, la majorite des TP rejetes (49 sur 65, soit "
        f"{by_conf['0.75-1.00']['rejected']/n_rejected*100:.1f}%) se trouvent dans le bin de confidence "
        "la plus elevee (>=0.75), simplement parce que ce bin concentre l'immense majorite des TP "
        "(1189 sur 1319). C'est ce nombre absolu qui est le plus preoccupant pour la soutenance : "
        f"{by_conf['0.75-1.00']['rejected']} cas ou le baseline etait tres confiant et avait raison, "
        "mais ou le classifier a neanmoins rejete la detection."
    )
    lines.append(
        "\nLe classifier est-il trop agressif ? Le taux de rejet TP global "
        f"({rejection_rate*100:.2f}%) doit etre mis en regard du gain obtenu : reduction du FP-R "
        "confusion_sans_arme de -64.3% (5.94% -> 2.12%, cf. PIPELINE_FINAL_DECISION.md). Le "
        "compromis est reel mais pas necessairement disqualifiant -- il depend du cout relatif "
        "attribue a un FP manque vs un TP rejete dans le contexte operationnel vise (une alerte "
        "manquee sur une vraie arme peut avoir un cout tres different d'une fausse alerte sur un "
        "telephone, selon le contexte de deploiement -- ce n'est pas un jugement que ce document "
        "peut trancher a la place de l'utilisateur final du systeme)."
    )

    lines.append("\n## Recommandation operationnelle\n")
    lines.append(
        "Un seuil de decision classifier plus conservateur que 0.50 (par exemple 0.30, acceptant "
        "plus de crops comme true_firearm) reduirait mecaniquement le taux de rejet TP, au prix "
        "d'un recall FP degrade en retour (cf. le balayage de seuil deja documente pour v2 dans "
        "`optimal_threshold.json` -- ce compromis a deja ete explore pour une version anterieure du "
        "classifier, pas encore reevalue avec Model B specifiquement). Une reevaluation du seuil "
        "optimal pour Model B, ou l'introduction d'un mode d'operation asymetrique (seuil different "
        "selon la classe ou la confidence baseline, par exemple ne jamais rejeter un TP a confidence "
        "baseline >=0.75), sont des pistes concretes a chiffrer avant toute decision -- non "
        "quantifiees dans le cadre de cette analyse (hors perimetre demande ici, qui est la "
        "quantification, pas la re-optimisation)."
    )

    OUT_MD.write_text("\n".join(lines))
    print(f"Report: {OUT_MD}")


if __name__ == "__main__":
    main()
