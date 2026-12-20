"""Selection purement automatique de 6 cas illustrant les points forts du
classifier de re-verification (config CONFIG-A : baseline conf>=0.25 +
classifier Model B @ 0.50), sur le test set complet.

Reutilise experiments/pipeline_raw_cache.json (aucune nouvelle inference)
et experiments/confusable_frames_inference.csv pour les objets COCO
(deja identifies par un YOLOv8s COCO pre-entraine lors d'une etape
anterieure du projet, reutilise plutot que reruns).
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
OUT_JSON = VIDEO_TEMPORAL_ROOT / "data" / "strong_wins_selection.json"

DOMINANT_OBJECTS = {"cell phone", "book", "backpack", "remote"}


def load_coco_objects():
    coco = {}
    with CONFUSABLE_CSV.open() as f:
        for row in csv.DictReader(f):
            name = Path(row["frame_path"]).name
            coco[name] = row["coco_detections_names"].split(";") if row["coco_detections_names"] else []
    return coco


def video_prefix(frame_name):
    return frame_name.split("_frame")[0]


def main():
    frames = json.loads(CACHE_JSON.read_text())
    coco_objects = load_coco_objects()
    print(f"Loaded {len(frames)} cached frames")

    cat1_candidates = []  # high-conf baseline + strong rejection
    cat2_candidates = []  # dominant confusable object handled
    cat3_candidates = []  # difficult / background scene handled

    for frame in frames:
        cat = frame["category"]
        objects = coco_objects.get(frame["frame"], [])

        for c, b, cf, pfp in frame["dets"]:
            if cf < 0.25:
                continue
            classifier_score = 1 - pfp  # P(true_firearm)

            # Categorie 1
            if cat == "confusion_sans_arme" and cf >= 0.60 and classifier_score <= 0.10:
                score = cf * (1 - classifier_score)
                cat1_candidates.append({
                    "frame": frame["frame"], "category": cat, "cls": c, "box": list(b),
                    "baseline_conf": cf, "classifier_score": classifier_score,
                    "score": score, "coco_objects": objects,
                })

            # Categorie 2
            if (cat == "confusion_sans_arme" and any(o in DOMINANT_OBJECTS for o in objects)
                    and 0.30 <= cf < 0.60 and classifier_score < 0.30):
                score = cf * (1 - classifier_score)
                cat2_candidates.append({
                    "frame": frame["frame"], "category": cat, "cls": c, "box": list(b),
                    "baseline_conf": cf, "classifier_score": classifier_score,
                    "score": score, "coco_objects": objects,
                })

            # Categorie 3
            if (cat in ("background_pur", "confusion_sans_arme") and 0.25 <= cf < 0.50
                    and classifier_score < 0.20):
                score = cf * (1 - classifier_score)
                cat3_candidates.append({
                    "frame": frame["frame"], "category": cat, "cls": c, "box": list(b),
                    "baseline_conf": cf, "classifier_score": classifier_score,
                    "score": score, "coco_objects": objects,
                })

    print(f"Candidates: CAT1={len(cat1_candidates)} CAT2={len(cat2_candidates)} CAT3={len(cat3_candidates)}")

    relaxations = []
    used_video_prefixes = set()

    def pick_two_diverse(candidates, key_fn, label):
        candidates = sorted(candidates, key=lambda x: -x["score"])
        selected = []
        seen_keys = set()
        for require_new_video in (True, False):
            for cand in candidates:
                if len(selected) == 2:
                    break
                if cand in selected:
                    continue
                vp = video_prefix(cand["frame"])
                if require_new_video and vp in used_video_prefixes:
                    continue
                key = key_fn(cand)
                if key not in seen_keys or len(selected) == 0:
                    selected.append(cand)
                    seen_keys.add(key)
                    used_video_prefixes.add(vp)
            if len(selected) == 2:
                break
        if len(selected) < 2:
            relaxations.append(f"{label}: critere de diversite relache")
            for cand in candidates:
                if cand not in selected:
                    selected.append(cand)
                    used_video_prefixes.add(video_prefix(cand["frame"]))
                if len(selected) == 2:
                    break
        if len(selected) < 2:
            relaxations.append(f"{label}: seulement {len(candidates)} candidats pour 2 places")
        return selected

    def obj_key(cand):
        return frozenset(cand["coco_objects"]) if cand["coco_objects"] else frozenset({"none"})

    cat1_selected = pick_two_diverse(cat1_candidates, obj_key, "CAT1 (high-conf rejected)")
    cat2_selected = pick_two_diverse(cat2_candidates, obj_key, "CAT2 (dominant object handled)")
    cat3_selected = pick_two_diverse(cat3_candidates, lambda c: c["frame"], "CAT3 (difficult scene handled)")

    for name, items in [("CAT1", cat1_selected), ("CAT2", cat2_selected), ("CAT3", cat3_selected)]:
        print(f"\n{name}:")
        for it in items:
            print(f"  {it['frame']} conf={it['baseline_conf']:.3f} classifier_score={it['classifier_score']:.4f} "
                  f"objects={it['coco_objects']} score={it['score']:.4f}")

    if relaxations:
        print("\nRelaxations:")
        for r in relaxations:
            print(f"  - {r}")

    result = {
        "config": "CONFIG-A (baseline>=0.25 ET classifier ModelB@0.50)",
        "selection": {
            "CAT1_HIGH_CONF_REJECTED": cat1_selected,
            "CAT2_DOMINANT_OBJECT_HANDLED": cat2_selected,
            "CAT3_DIFFICULT_SCENE_HANDLED": cat3_selected,
        },
        "relaxations": relaxations,
        "candidate_pool_sizes": {
            "cat1": len(cat1_candidates), "cat2": len(cat2_candidates), "cat3": len(cat3_candidates),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2))
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
