"""Video-level (cluster) bootstrap confidence intervals for the in-domain false positive rates,
paired differences and mAP50, and source-clustered intervals for AI Weapons.

Reads results/in_domain/pipeline_raw_cache.json and results/cross_domain/crossdomain_raw_cache.json
(no inference) and writes results/statistics/video_level_ci.json.

Cluster = test clip (frame name without the _frameNNNNNN suffix; 61 clips, 32 in confusion_without_gun).
Per category: the category's clips are resampled with replacement and all their frames in that category
are kept (rate = false-alarm frames / frames). mAP50: the 61 test clips are resampled. Frame-level
intervals are computed with the same code and random generator for comparison.
AI Weapons has no video structure: images are clustered by source id (256 images, 250 sources).
1,000 resamples, numpy default_rng(42), percentile intervals.

Usage: python scripts/video_level_ci.py [--out results/statistics/video_level_ci.json]
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
import definitive_comparison_q2 as q  # noqa: E402
from ultralytics.utils.metrics import ap_per_class  # noqa: E402

NB = 1000
IOUS = q.IOU_THRESHOLDS_MAP
CATS = q.CATEGORIES
SYS = {"baseline@0.25": lambda cf, p: cf >= 0.25, "CONFIG-A": lambda cf, p: cf >= 0.25 and p < 0.50,
       "baseline@0.50": lambda cf, p: cf >= 0.50,
       "Conservative": lambda cf, p: cf >= 0.25 and (cf >= 0.75 or p < 0.50)}


def frame_tp(f, keep):
    """Per-frame TP flags at IoU 0.50:0.95 (matching is within-frame and confidence-descending,
    identical to the global procedure of definitive_comparison_q2.compute_map)."""
    preds = sorted([(c, b, cf) for c, b, cf, p in f["dets"] if keep(cf, p)], key=lambda x: -x[2])
    gts = f["gt"]
    used = np.zeros((len(gts), len(IOUS)), bool)
    out = []
    for c, b, cf in preds:
        tp = np.zeros(len(IOUS), bool)
        if gts:
            ious = np.array([q.iou(b, g[1]) if g[0] == c else -1.0 for g in gts])
            for t, thr in enumerate(IOUS):
                valid = (ious >= thr) & ~used[:, t]
                if valid.any():
                    j = int(np.argmax(np.where(valid, ious, -1)))
                    used[j, t] = True
                    tp[t] = True
        out.append((tp, cf, c))
    return out, [g[0] for g in gts]


def ci(a):
    a = np.asarray(a)
    return [round(float(np.percentile(a, 2.5)), 6), round(float(np.percentile(a, 97.5)), 6)]


def in_domain(frames):
    vid = [re.sub(r"_frame\d+\.jpg$", "", f["frame"]) for f in frames]
    fa = {s: np.array([q.match_and_count_fp([(c, tuple(b), cf) for c, b, cf, p in f["dets"] if k(cf, p)],
                                             [(c, tuple(b)) for c, b in f["gt"]]) > 0 for f in frames], dtype=float)
          for s, k in SYS.items()}
    cat = np.array([f["category"] for f in frames])
    ptp = {s: [frame_tp(f, SYS[s]) for f in frames] for s in ["baseline@0.25", "CONFIG-A"]}

    def map50(s, idx):
        tp, conf, pc, tc = [], [], [], []
        for i in idx:
            pr, g = ptp[s][i]
            for t, cf, c in pr:
                tp.append(t)
                conf.append(cf)
                pc.append(c)
            tc += g
        r = ap_per_class(np.array(tp), np.array(conf), np.array(pc), np.array(tc), names=q.CLASS_NAMES)
        return float(r[5][:, 0].mean())

    rng = np.random.default_rng(42)
    res = {"method": {"n_bootstrap": NB, "seed": 42, "rng": "numpy default_rng",
                      "cluster": "test clip (frame name without _frameNNNNNN suffix)",
                      "per_category": "resample the category's clips with replacement; all frames of each drawn clip "
                                      "in that category; rate = false-alarm frames / frames",
                      "map50": "resample the 61 test clips with replacement"},
           "videos_per_category": {}, "rates": {}, "paired_differences_pp": {}, "map50": {}}
    varr = np.array(vid)
    for c in CATS:
        m = cat == c
        vids = sorted(set(varr[m]))
        res["videos_per_category"][c] = {"frames": int(m.sum()), "videos": len(vids)}
        groups = [np.where(m & (varr == v))[0] for v in vids]
        fidx = np.where(m)[0]
        vb = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(NB)]
        fb = [rng.choice(fidx, len(fidx)) for _ in range(NB)]
        res["rates"][c] = {}
        for s in SYS:
            res["rates"][c][s] = {"point_pct": round(100 * fa[s][m].mean(), 4), "count": int(fa[s][m].sum()),
                                  "ci_frame_pct": [round(100 * x, 2) for x in ci([fa[s][i].mean() for i in fb])],
                                  "ci_video_pct": [round(100 * x, 2) for x in ci([fa[s][i].mean() for i in vb])]}
        res["paired_differences_pp"][c] = {}
        for a, b in [("CONFIG-A", "baseline@0.25"), ("CONFIG-A", "baseline@0.50"), ("Conservative", "baseline@0.50")]:
            d = fa[a] - fa[b]
            res["paired_differences_pp"][c][f"{a} - {b}"] = {
                "point": round(100 * d[m].mean(), 3),
                "ci_frame": [round(100 * x, 2) for x in ci([d[i].mean() for i in fb])],
                "ci_video": [round(100 * x, 2) for x in ci([d[i].mean() for i in vb])]}
    allv = sorted(set(vid))
    vg = {v: [] for v in allv}
    for i, v in enumerate(vid):
        vg[v].append(i)
    vg = [np.array(vg[v]) for v in allv]
    n = len(frames)
    vb = [np.concatenate([vg[j] for j in rng.integers(0, len(vg), len(vg))]) for _ in range(NB)]
    fb = [rng.integers(0, n, n) for _ in range(NB)]
    for s in ["baseline@0.25", "CONFIG-A"]:
        res["map50"][s] = {"point": round(map50(s, range(n)), 4),
                           "ci_frame": [round(x, 4) for x in ci([map50(s, i) for i in fb])],
                           "ci_video": [round(x, 4) for x in ci([map50(s, i) for i in vb])]}
    res["n_test_videos"] = len(allv)
    return res


def cross_domain(images):
    src = [re.match(r"original_size_(img_\d+)_jpg", i["image"]).group(1) for i in images]
    systems = {"baseline@0.25": lambda d: d[2] >= 0.25, "CONFIG-A@0.25": lambda d: d[2] >= 0.25 and d[3] < 0.5,
               "baseline@0.10": lambda d: d[2] >= 0.10, "CONFIG-B@0.10": lambda d: d[2] >= 0.10 and d[3] < 0.5,
               "baseline@0.05": lambda d: d[2] >= 0.05, "CONFIG-C@0.05": lambda d: d[2] >= 0.05 and d[3] < 0.5,
               "baseline@0.50": lambda d: d[2] >= 0.50}
    fa = {s: np.array([any(k(d) for d in im["dets"]) for im in images], float) for s, k in systems.items()}
    grp = {}
    for i, s in enumerate(src):
        grp.setdefault(s, []).append(i)
    grp = [np.array(v) for v in grp.values()]
    rng = np.random.default_rng(42)
    n = len(images)
    cb = [np.concatenate([grp[j] for j in rng.integers(0, len(grp), len(grp))]) for _ in range(NB)]
    ib = [rng.integers(0, n, n) for _ in range(NB)]
    pct = lambda a: [round(100 * float(np.percentile(a, 2.5)), 2), round(100 * float(np.percentile(a, 97.5)), 2)]
    out = {s: {"count": int(fa[s].sum()), "point_pct": round(100 * float(fa[s].mean()), 2),
               "ci_image_pct": pct([fa[s][i].mean() for i in ib]),
               "ci_source_cluster_pct": pct([fa[s][i].mean() for i in cb])} for s in systems}
    return {"note": f"no video structure; {n} images from {len(grp)} source ids; cluster = source id",
            "systems": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "statistics" / "video_level_ci.json"))
    args = ap.parse_args()
    frames = json.loads((ROOT / "results/in_domain/pipeline_raw_cache.json").read_text())
    images = json.loads((ROOT / "results/cross_domain/crossdomain_raw_cache.json").read_text())
    res = in_domain(frames)
    res["cross_domain_ai_weapons"] = cross_domain(images)
    Path(args.out).write_text(json.dumps(res, indent=1))
    for c, d in res["rates"].items():
        for s, v in d.items():
            print(f"{c:<20}{s:<15}{v['count']:>4} {v['point_pct']:6.2f}  video {v['ci_video_pct']}")
    print(json.dumps(res["map50"]))


if __name__ == "__main__":
    main()
