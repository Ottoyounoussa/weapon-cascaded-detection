"""Selection purement automatique de 6 exemples qualitatifs convaincants
pour la figure de l'article, sur le test set complet (2358 frames).

Reutilise :
- experiments/pipeline_raw_cache.json (baseline conf=0.05 floor + probas
  classifier Model B deja calculees, aucune nouvelle inference)
- experiments/confusable_frames_inference.csv (objets COCO deja identifies
  par un YOLOv8s COCO pre-entraine lors de la phase d'extraction ciblee du
  projet ; reutilise plutot que rerun, mêmes frames, meme modele COCO)

Config : baseline conf>=0.25 + classifier @ 0.50 (CONFIG-A, la config
retenue, cf. PIPELINE_FINAL_DECISION.md).

Categories (noms internes du projet) :
- confusion_sans_arme : objet(s) confusable(s) COCO, pas d'arme reelle
- confusion_pure : objet(s) confusable(s) COCO ET arme reelle
- armes_propres ("clean_firearms" dans la consigne) : arme reelle, pas
  d'objet confusable
- background_pur : rien
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import csv
import json
from pathlib import Path

VIDEO_TEMPORAL_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
CACHE_JSON = VIDEO_TEMPORAL_ROOT / "experiments" / "pipeline_raw_cache.json"
CONFUSABLE_CSV = VIDEO_TEMPORAL_ROOT / "experiments" / "confusable_frames_inference.csv"
TEST_IMAGES_DIR = VIDEO_TEMPORAL_ROOT / "datasets" / "processed_targeted" / "test" / "images"

OUT_JSON = VIDEO_TEMPORAL_ROOT / "data" / "qualitative_selection.json"

ENTRY_THRESHOLD = 0.25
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


def best_gt_match(box, cls_id, gt_boxes):
    best_iou = 0.0
    for gcls, gbox in gt_boxes:
        if gcls != cls_id:
            continue
        v = iou(box, gbox)
        if v > best_iou:
            best_iou = v
    return best_iou


def load_coco_objects():
    coco = {}
    with CONFUSABLE_CSV.open() as f:
        for row in csv.DictReader(f):
            name = Path(row["frame_path"]).name
            coco[name] = row["coco_detections_names"].split(";") if row["coco_detections_names"] else []
    return coco


def main():
    frames = json.loads(CACHE_JSON.read_text())
    coco_objects = load_coco_objects()
    print(f"Loaded {len(frames)} cached frames")

    # --- Candidate pools ---
    success_candidates = []  # confusion_sans_arme, baseline FP correctly rejected
    preserved_candidates = []  # armes_propres, TP correctly kept
    miss_candidates = []  # GT present, baseline finds nothing matching it
    overreject_candidates = []  # baseline TP, classifier wrongly rejects

    for frame in frames:
        cat = frame["category"]
        gt_boxes = [(c, tuple(b)) for c, b in frame["gt"]]
        dets = [(c, tuple(b), cf, pfp) for c, b, cf, pfp in frame["dets"]]
        objects = coco_objects.get(frame["frame"], [])

        # SUCCESS_STRONG_FP: confusion_sans_arme, no real GT gun expected in this category
        if cat == "confusion_sans_arme":
            for c, b, cf, pfp in dets:
                if cf >= 0.35 and (1 - pfp) < 0.30:  # classifier true_firearm prob < 0.30
                    score = cf * pfp  # baseline_conf * (1 - classifier_prob_true_firearm)
                    success_candidates.append({
                        "frame": frame["frame"], "category": cat, "cls": c, "box": b,
                        "baseline_conf": cf, "classifier_prob_true_firearm": 1 - pfp,
                        "score": score, "coco_objects": objects, "gt_boxes": gt_boxes,
                    })

        # PRESERVED_STRONG_TP: armes_propres ("clean_firearms"), strong TP kept
        if cat == "armes_propres":
            for c, b, cf, pfp in dets:
                if cf >= 0.7 and (1 - pfp) >= 0.85:
                    gt_iou = best_gt_match(b, c, gt_boxes)
                    if gt_iou >= 0.7:
                        score = cf * (1 - pfp)
                        preserved_candidates.append({
                            "frame": frame["frame"], "category": cat, "cls": c, "box": b,
                            "baseline_conf": cf, "classifier_prob_true_firearm": 1 - pfp,
                            "gt_iou": gt_iou, "score": score, "coco_objects": objects, "gt_boxes": gt_boxes,
                        })

        # FAILURE 3a: baseline miss (GT present, no detection matches it at IoU>=0.5)
        if cat in ("confusion_pure", "armes_propres") and gt_boxes:
            any_kept_det = [(c, b, cf) for c, b, cf, pfp in dets if cf >= ENTRY_THRESHOLD]
            matched = False
            for gcls, gbox in gt_boxes:
                for c, b, cf in any_kept_det:
                    if c == gcls and iou(b, gbox) >= 0.5:
                        matched = True
            all_dets_any_conf = [(c, b, cf) for c, b, cf, pfp in dets]
            matched_any_conf = False
            for gcls, gbox in gt_boxes:
                for c, b, cf in all_dets_any_conf:
                    if c == gcls and iou(b, gbox) >= 0.5:
                        matched_any_conf = True
            if not matched_any_conf:
                miss_candidates.append({
                    "frame": frame["frame"], "category": cat, "gt_boxes": gt_boxes,
                    "coco_objects": objects, "score": len(gt_boxes),
                })

        # FAILURE 3b: classifier over-reject (baseline TP with conf>=0.5, classifier rejects <0.3)
        for c, b, cf, pfp in dets:
            if cf >= 0.5 and (1 - pfp) < 0.3:
                gt_iou = best_gt_match(b, c, gt_boxes)
                if gt_iou >= 0.5:
                    overreject_candidates.append({
                        "frame": frame["frame"], "category": cat, "cls": c, "box": b,
                        "baseline_conf": cf, "classifier_prob_true_firearm": 1 - pfp,
                        "gt_iou": gt_iou, "score": cf * gt_iou, "coco_objects": objects, "gt_boxes": gt_boxes,
                    })

    print(f"Candidates: SUCCESS={len(success_candidates)} PRESERVED={len(preserved_candidates)} "
          f"MISS={len(miss_candidates)} OVERREJECT={len(overreject_candidates)}")

    relaxations = []

    def video_prefix(frame_name):
        return frame_name.split("_frame")[0]

    used_video_prefixes = set()

    # --- SUCCESS: 2 highest score, ideally different COCO objects AND
    # different source videos (secondary, automatic tiebreaker -- among
    # candidates satisfying the COCO-object-diversity requirement, prefer
    # distinct video sources so the 6 examples don't visually repeat the
    # same scene/actor).
    success_candidates.sort(key=lambda x: -x["score"])
    success_selected = []
    seen_objects = set()
    for require_new_video in (True, False):
        for cand in success_candidates:
            if len(success_selected) == 2:
                break
            if cand in success_selected:
                continue
            obj_set = frozenset(cand["coco_objects"]) if cand["coco_objects"] else frozenset({"none"})
            vp = video_prefix(cand["frame"])
            if require_new_video and vp in used_video_prefixes:
                continue
            if not (obj_set & seen_objects) or len(success_selected) == 0:
                success_selected.append(cand)
                seen_objects |= obj_set
                used_video_prefixes.add(vp)
        if len(success_selected) == 2:
            break
    if len(success_selected) < 2:
        relaxations.append("SUCCESS: critere de diversite d'objet COCO relache (pas assez de candidats avec objets distincts)")
        for cand in success_candidates:
            if cand not in success_selected:
                success_selected.append(cand)
                used_video_prefixes.add(video_prefix(cand["frame"]))
            if len(success_selected) == 2:
                break
    if len(success_selected) < 2:
        relaxations.append(f"SUCCESS: seuils stricts relaches (seulement {len(success_candidates)} candidats pour 2 places)")

    # --- PRESERVED: 2 highest score, ideally 1 handgun + 1 machine_gun,
    # secondary tiebreaker on distinct video source (same principle as SUCCESS) ---
    preserved_candidates.sort(key=lambda x: -x["score"])
    preserved_selected = []
    seen_classes = set()
    for require_new_video in (True, False):
        for cand in preserved_candidates:
            if len(preserved_selected) == 2:
                break
            if cand in preserved_selected:
                continue
            vp = video_prefix(cand["frame"])
            if require_new_video and vp in used_video_prefixes:
                continue
            if cand["cls"] not in seen_classes or len(preserved_selected) == 0:
                preserved_selected.append(cand)
                seen_classes.add(cand["cls"])
                used_video_prefixes.add(vp)
        if len(preserved_selected) == 2:
            break
    if len(preserved_selected) < 2 or len(seen_classes) < 2:
        relaxations.append("PRESERVED: critere de diversite de classe (Handgun/Machine_Gun) et/ou de source video relache")
        for cand in preserved_candidates:
            if cand not in preserved_selected:
                preserved_selected.append(cand)
                used_video_prefixes.add(video_prefix(cand["frame"]))
            if len(preserved_selected) == 2:
                break

    # --- FAILURE : meme principe, preferer une video source non deja utilisee ---
    miss_candidates.sort(key=lambda x: -x["score"])
    overreject_candidates.sort(key=lambda x: -x["score"])
    failure_selected = []
    miss_pick = next((c for c in miss_candidates if video_prefix(c["frame"]) not in used_video_prefixes), None)
    if miss_pick is None and miss_candidates:
        miss_pick = miss_candidates[0]
        relaxations.append("FAILURE 3a (baseline miss) : source video deja utilisee ailleurs, reprise faute de mieux")
    if miss_pick:
        failure_selected.append(miss_pick)
        used_video_prefixes.add(video_prefix(miss_pick["frame"]))
    else:
        relaxations.append("FAILURE 3a (baseline miss) : aucun candidat trouve avec les criteres definis")

    overreject_pick = next((c for c in overreject_candidates if video_prefix(c["frame"]) not in used_video_prefixes), None)
    if overreject_pick is None and overreject_candidates:
        overreject_pick = overreject_candidates[0]
        relaxations.append("FAILURE 3b (classifier over-reject) : source video deja utilisee ailleurs, reprise faute de mieux")
    if overreject_pick:
        failure_selected.append(overreject_pick)
        used_video_prefixes.add(video_prefix(overreject_pick["frame"]))
    else:
        relaxations.append("FAILURE 3b (classifier over-reject) : aucun candidat trouve avec les criteres definis")

    all_selected = {
        "SUCCESS_STRONG_FP": success_selected[:2],
        "PRESERVED_STRONG_TP": preserved_selected[:2],
        "FAILURE_INSTRUCTIVE": failure_selected,
    }

    for key, items in all_selected.items():
        print(f"\n{key}:")
        for it in items:
            print(f"  {it['frame']} score={it.get('score', 'n/a')}")

    if relaxations:
        print("\nRelaxations appliquees:")
        for r in relaxations:
            print(f"  - {r}")

    result = {
        "config": "CONFIG-A (baseline>=0.25 ET classifier ModelB@0.50)",
        "selection": all_selected,
        "relaxations": relaxations,
        "candidate_pool_sizes": {
            "success": len(success_candidates), "preserved": len(preserved_candidates),
            "miss": len(miss_candidates), "overreject": len(overreject_candidates),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2))
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
