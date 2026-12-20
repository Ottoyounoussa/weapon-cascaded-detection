"""Evalue CONFIG-A vs CONFIG-A-CONSERVATIVE sur AI Weapons (256 images,
cross-domain). Toute detection est un FP par construction (pas de vraie
arme dans ce dataset) : le bypass a conf>=0.75 ne peut donc QUE degrader
le FP-R ici (aucun TP a proteger, contrairement a l'in-domain), ce qui est
documente honnetement plutot que suppose.

Reutilise experiments/crossdomain_raw_cache.json (aucune nouvelle
inference).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config as _cfg  # repository-level path configuration
import json
import random
from pathlib import Path

import numpy as np

VIDEO_TEMPORAL_ROOT = _cfg.VIDEO_TEMPORAL_ROOT
CACHE_JSON = VIDEO_TEMPORAL_ROOT / "experiments" / "crossdomain_raw_cache.json"
OUT_JSON = VIDEO_TEMPORAL_ROOT / "data" / "conservative_crossdomain.json"

N_BOOTSTRAP = 1000
SEED = 42
BYPASS_THRESHOLD = 0.75
ENTRY_THRESHOLD = 0.25  # CONFIG-A / CONFIG-A-CONSERVATIVE partagent le meme seuil d'entree bas
CLASSIFIER_DECISION_THRESHOLD = 0.50
THRESHOLDS = ["0.25", "0.1", "0.05"]
THRESHOLD_VALUES = {"0.25": 0.25, "0.1": 0.10, "0.05": 0.05}


def keep_config_a(conf, pfp, report_thr):
    return conf >= report_thr and (1 - pfp) >= CLASSIFIER_DECISION_THRESHOLD


def keep_conservative(conf, pfp, report_thr):
    if conf < report_thr:
        return False
    if conf >= BYPASS_THRESHOLD:
        return True
    if conf < ENTRY_THRESHOLD:
        return False
    return (1 - pfp) >= CLASSIFIER_DECISION_THRESHOLD


def hit(image_dets, report_thr, keep_fn):
    return any(keep_fn(cf, pfp, report_thr) for c, b, cf, pfp in image_dets)


def main():
    images = json.loads(CACHE_JSON.read_text())
    print(f"Loaded {len(images)} AI Weapons images")

    n = len(images)
    rng = random.Random(SEED)

    point = {"config_a": {}, "conservative": {}}
    for thr in THRESHOLDS:
        tv = THRESHOLD_VALUES[thr]
        hits_a = sum(1 for img in images if hit(img["dets"], tv, keep_config_a))
        hits_c = sum(1 for img in images if hit(img["dets"], tv, keep_conservative))
        point["config_a"][thr] = hits_a / n
        point["conservative"][thr] = hits_c / n

    print("Point estimates (FP-R):")
    for thr in THRESHOLDS:
        print(f"  @{thr}: CONFIG-A={point['config_a'][thr]*100:.2f}% CONSERVATIVE={point['conservative'][thr]*100:.2f}%")

    airsoft_idx = [i for i, img in enumerate(images) if img["ai_weapons_class"] == "Airsoft Gun"]
    toy_idx = [i for i, img in enumerate(images) if img["ai_weapons_class"] == "Toy Gun"]

    point_strat = {"airsoft": {"config_a": {}, "conservative": {}}, "toy": {"config_a": {}, "conservative": {}}}
    for thr in THRESHOLDS:
        tv = THRESHOLD_VALUES[thr]
        for key, idx_list in [("airsoft", airsoft_idx), ("toy", toy_idx)]:
            hits_a = sum(1 for i in idx_list if hit(images[i]["dets"], tv, keep_config_a))
            hits_c = sum(1 for i in idx_list if hit(images[i]["dets"], tv, keep_conservative))
            point_strat[key]["config_a"][thr] = hits_a / len(idx_list)
            point_strat[key]["conservative"][thr] = hits_c / len(idx_list)

    # Bootstrap
    samples_a = {thr: [] for thr in THRESHOLDS}
    samples_c = {thr: [] for thr in THRESHOLDS}
    for _ in range(N_BOOTSTRAP):
        sample_idx = [rng.randrange(n) for _ in range(n)]
        for thr in THRESHOLDS:
            tv = THRESHOLD_VALUES[thr]
            hits_a = sum(1 for i in sample_idx if hit(images[i]["dets"], tv, keep_config_a))
            hits_c = sum(1 for i in sample_idx if hit(images[i]["dets"], tv, keep_conservative))
            samples_a[thr].append(hits_a / n)
            samples_c[thr].append(hits_c / n)

    def ci(values):
        arr = np.array(values)
        return {"mean": float(np.mean(arr)), "ci95_low": float(np.percentile(arr, 2.5)), "ci95_high": float(np.percentile(arr, 97.5))}

    bootstrap = {"config_a": {thr: ci(samples_a[thr]) for thr in THRESHOLDS},
                 "conservative": {thr: ci(samples_c[thr]) for thr in THRESHOLDS}}

    print("\nBootstrap CI:")
    for thr in THRESHOLDS:
        a, c = bootstrap["config_a"][thr], bootstrap["conservative"][thr]
        print(f"  @{thr}: CONFIG-A={a['mean']*100:.2f}% [{a['ci95_low']*100:.2f}, {a['ci95_high']*100:.2f}] "
              f"CONSERVATIVE={c['mean']*100:.2f}% [{c['ci95_low']*100:.2f}, {c['ci95_high']*100:.2f}]")

    result = {
        "n_images": n,
        "point_estimates": point,
        "point_estimates_by_type": point_strat,
        "bootstrap": bootstrap,
        "n_bootstrap": N_BOOTSTRAP, "seed": SEED,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2))
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
