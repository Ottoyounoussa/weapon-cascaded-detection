"""Paired McNemar tests of CONFIG-A against the thresholded baseline at 0.50.

Inputs are the published inference caches only (no model, no image):
  results/in_domain/pipeline_raw_cache.json      (2,358 test frames)
  results/cross_domain/crossdomain_raw_cache.json (256 AI Weapons images)

Per-frame false alarm: at least one kept detection that is not matched (IoU >= 0.5,
same class, greedy in cache order) to a ground-truth box; same rule as
scripts/eval/definitive_comparison_q2.py. Cross-domain: every kept detection is a
false alarm. CONFIG-A keeps a detection if conf >= 0.25 and P(FP) < 0.50;
baseline@0.50 keeps it if conf >= 0.50.

The test is the exact two-sided binomial McNemar test on the discordant pairs.
Standard library only.
"""
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as _cfg  # noqa: E402

ROOT = _cfg.REPO_ROOT
CATEGORIES = ["confusion_sans_arme", "confusion_pure", "armes_propres", "background_pur"]


def keep_baseline(d, thr=0.50):
    return d[2] >= thr


def keep_config_a(d):
    return d[2] >= 0.25 and d[3] < 0.50


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def has_fp(dets, gt):
    used = [False] * len(gt)
    for cls_id, box, _conf, _pfp in dets:
        best, best_j = 0.0, -1
        for j, (gcls, gbox) in enumerate(gt):
            if used[j] or gcls != cls_id:
                continue
            v = iou(box, gbox)
            if v > best:
                best, best_j = v, j
        if best >= 0.5:
            used[best_j] = True
        else:
            return True
    return False


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def report(label, pairs):
    n = len(pairs)
    base = sum(x for x, _ in pairs)
    conf_a = sum(y for _, y in pairs)
    only_base = sum(1 for x, y in pairs if x and not y)
    only_a = sum(1 for x, y in pairs if y and not x)
    print(f"{label:<22} n={n:4d}  baseline@0.50 {base:3d} ({100 * base / n:5.2f} %)  "
          f"CONFIG-A {conf_a:3d} ({100 * conf_a / n:5.2f} %)  "
          f"only baseline {only_base:3d}  only CONFIG-A {only_a:3d}  "
          f"McNemar exact p = {mcnemar_exact(only_base, only_a):.3f}")


def main():
    frames = json.loads((ROOT / "results/in_domain/pipeline_raw_cache.json").read_text())
    by_cat = defaultdict(list)
    for f in frames:
        gt = [(c, tuple(b)) for c, b in f["gt"]]
        x = has_fp([d for d in f["dets"] if keep_baseline(d)], gt)
        y = has_fp([d for d in f["dets"] if keep_config_a(d)], gt)
        by_cat[f["category"]].append((x, y))
    print("In-domain test split (per-frame false alarm)")
    for cat in CATEGORIES:
        report(cat, by_cat[cat])

    images = json.loads((ROOT / "results/cross_domain/crossdomain_raw_cache.json").read_text())
    by_sub = defaultdict(list)
    for im in images:
        pair = (any(keep_baseline(d) for d in im["dets"]), any(keep_config_a(d) for d in im["dets"]))
        by_sub["all"].append(pair)
        by_sub[im["ai_weapons_class"]].append(pair)
    print("\nCross-domain AI Weapons (per-image false alarm)")
    for key in ["all"] + sorted(k for k in by_sub if k != "all"):
        report(key, by_sub[key])


if __name__ == "__main__":
    main()
