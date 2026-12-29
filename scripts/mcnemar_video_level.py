"""Video-clustered McNemar tests (in-domain) and source-clustered tests (AI Weapons).

Usage: python scripts/mcnemar_video_level.py [--out results/statistics/mcnemar_video_level.json]
Inputs: results/in_domain/pipeline_raw_cache.json, results/cross_domain/crossdomain_raw_cache.json
Standard library only.

Per frame (or image), a system raises a false alarm if at least one kept detection is not matched
(IoU >= 0.5, same class, greedy in cache order) to a ground-truth box. Cross-domain: any kept detection.

Tests reported for each comparison A vs B:
  frame_exact     exact McNemar on frames (independence assumed; reference)
  video_binary    exact McNemar on clusters, a cluster counting as positive if >= 1 false-alarm frame
  durkalski       clustered McNemar (Durkalski et al., 2003): X2 = (sum d_k)^2 / sum d_k^2, d_k = b_k - c_k,
                  b_k / c_k = frames of cluster k where only A / only B raises a false alarm; chi2(1)
  sign_flip       permutation test on d_k (random swap of A/B labels within each cluster), two-sided on
                  |sum d_k|; exact when <= 20 clusters have d_k != 0, otherwise 200,000 Monte Carlo draws
Two cluster keys: 'clip' = frame name without _frameNNNNNN (61 test clips, 32 in confusion_without_gun);
'video' = name up to _V<n> (merges the _HB_1/_HB_2 parts; 58 test units, 30 in confusion_without_gun).
"""
import itertools
import json
import random
import re
from collections import defaultdict
from math import comb, erfc, sqrt
from pathlib import Path

R = Path(__file__).resolve().parents[1]

SYSTEMS = {
    "CONFIG-A": lambda d: d[2] >= 0.25 and d[3] < 0.50,
    "Conservative": lambda d: d[2] >= 0.25 and (d[2] >= 0.75 or d[3] < 0.50),
}
for t in (0.44, 0.50, 0.60, 0.64):
    SYSTEMS[f"baseline@{t:.2f}"] = (lambda t: lambda d: d[2] >= t)(t)

KEYS = {
    "clip": lambda n: re.sub(r"_frame\d+\.jpg$", "", n),
    "video": lambda n: re.match(r"(.*?_V\d+)_", n).group(1),
}


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match(dets, gt):
    """Return (has_false_alarm, n_true_positive_detections)."""
    used = [False] * len(gt)
    fp = False
    tp = 0
    for c, box, _cf, _p in dets:
        best, bj = 0.0, -1
        for j, (gc, gb) in enumerate(gt):
            if used[j] or gc != c:
                continue
            v = iou(box, gb)
            if v > best:
                best, bj = v, j
        if best >= 0.5:
            used[bj] = True
            tp += 1
        else:
            fp = True
    return fp, tp


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def durkalski(d):
    num = sum(d) ** 2
    den = sum(x * x for x in d)
    if den == 0:
        return None, 1.0
    x2 = num / den
    return x2, erfc(sqrt(x2 / 2))


def sign_flip(d, n_mc=200_000, seed=42):
    nz = [x for x in d if x != 0]
    obs = abs(sum(nz))
    if not nz:
        return 1.0, "exact"
    if len(nz) <= 20:
        hits = sum(1 for s in itertools.product((1, -1), repeat=len(nz))
                   if abs(sum(a * b for a, b in zip(s, nz))) >= obs)
        return hits / 2 ** len(nz), "exact"
    rng = random.Random(seed)
    hits = sum(1 for _ in range(n_mc) if abs(sum(x if rng.random() < 0.5 else -x for x in nz)) >= obs)
    return (hits + 1) / (n_mc + 1), f"monte_carlo_{n_mc}"


def compare(units, a, b, key):
    """units: list of dicts with 'cluster' and per-system boolean false alarms."""
    bf = sum(1 for u in units if u[a] and not u[b])
    cf = sum(1 for u in units if u[b] and not u[a])
    cl = defaultdict(lambda: [0, 0, False, False])
    for u in units:
        k = cl[u[key]]
        k[0] += u[a] and not u[b]
        k[1] += u[b] and not u[a]
        k[2] |= u[a]
        k[3] |= u[b]
    vb = sum(1 for v in cl.values() if v[2] and not v[3])
    vc = sum(1 for v in cl.values() if v[3] and not v[2])
    d = [v[0] - v[1] for v in cl.values()]
    x2, pd = durkalski(d)
    ps, how = sign_flip(d)
    return {
        "n_units": len(units), "n_clusters": len(cl),
        "false_alarms": {a: sum(u[a] for u in units), b: sum(u[b] for u in units)},
        "frame_exact": {"only_A": bf, "only_B": cf, "p": round(exact_mcnemar(bf, cf), 4)},
        "video_binary": {"only_A": vb, "only_B": vc,
                         "both": sum(1 for v in cl.values() if v[2] and v[3]),
                         "neither": sum(1 for v in cl.values() if not v[2] and not v[3]),
                         "p": round(exact_mcnemar(vb, vc), 4)},
        "durkalski": {"X2": None if x2 is None else round(x2, 3), "p": round(pd, 4),
                      "clusters_with_discordance": sum(1 for x in d if x)},
        "sign_flip": {"p": round(ps, 4), "method": how},
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(R / "results" / "statistics" / "mcnemar_video_level.json"))
    OUT = ap.parse_args().out
    frames = json.loads((R / "results/in_domain/pipeline_raw_cache.json").read_text())
    units = []
    per_video = defaultdict(lambda: defaultdict(int))
    for f in frames:
        gt = [(c, tuple(b)) for c, b in f["gt"]]
        u = {"category": f["category"]}
        for k, fn in KEYS.items():
            u[k] = fn(f["frame"])
        for s, keep in SYSTEMS.items():
            fp, tp = match([d for d in f["dets"] if keep(d)], gt)
            u[s] = fp
            pv = per_video[u["clip"]]
            if f["category"] == "confusion_sans_arme":
                pv[f"csg_fp_frames|{s}"] += fp
            if f["category"] == "armes_propres":
                pv[f"clean_tp_detections|{s}"] += tp
        units.append(u)
    csg = [u for u in units if u["category"] == "confusion_sans_arme"]
    pairs = [("CONFIG-A", "baseline@0.50"), ("CONFIG-A", "baseline@0.60"), ("CONFIG-A", "baseline@0.64"),
             ("Conservative", "baseline@0.50"), ("Conservative", "baseline@0.60"),
             ("Conservative", "baseline@0.44")]
    res = {"in_domain": {}, "cross_domain": {}}
    for scope, us in [("confusion_without_gun", csg), ("all_test_frames", units)]:
        res["in_domain"][scope] = {}
        for a, b in pairs:
            res["in_domain"][scope][f"{a} vs {b}"] = {k: compare(us, a, b, k) for k in KEYS}

    images = json.loads((R / "results/cross_domain/crossdomain_raw_cache.json").read_text())
    xu = []
    for im in images:
        u = {"source": re.match(r"original_size_(img_\d+)_jpg", im["image"]).group(1), "image": im["image"]}
        for s, keep in SYSTEMS.items():
            u[s] = any(keep(d) for d in im["dets"])
        xu.append(u)
    for a, b in [("Conservative", "baseline@0.44"), ("CONFIG-A", "baseline@0.50")]:
        res["cross_domain"][f"{a} vs {b}"] = {"image": compare(xu, a, b, "image"),
                                             "source_id": compare(xu, a, b, "source")}
    res["per_clip_counts"] = {k: dict(v) for k, v in sorted(per_video.items())}
    json.dump(res, open(OUT, "w"), indent=1)

    def line(name, r):
        return (f"{name:<38} FA {list(r['false_alarms'].values())}  frame p={r['frame_exact']['p']:.4f} "
                f"({r['frame_exact']['only_A']}/{r['frame_exact']['only_B']})  "
                f"video-binary p={r['video_binary']['p']:.4f} ({r['video_binary']['only_A']}/{r['video_binary']['only_B']})  "
                f"Durkalski p={r['durkalski']['p']:.4f}  sign-flip p={r['sign_flip']['p']:.4f}  [{r['n_clusters']} clusters]")
    for scope, d in res["in_domain"].items():
        print(f"\n== {scope}")
        for name, r in d.items():
            for k in KEYS:
                print(line(f"{name} [{k}]", r[k]))
    print("\n== cross-domain AI Weapons")
    for name, r in res["cross_domain"].items():
        for k in ("image", "source_id"):
            print(line(f"{name} [{k}]", r[k]))


if __name__ == "__main__":
    main()
