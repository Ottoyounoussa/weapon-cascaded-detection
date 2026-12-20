"""Raw counts for Table 4 (AI Weapons cross-domain, 256 images).
An image counts as a false alarm if it has at least one detection kept by the system at the threshold.
CIs are read from ci_metrics_config_a.json (bootstrap, 1000 resamples, seed 42), not recomputed."""
import csv, json
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import config as _cfg
rows = list(csv.DictReader(open(_cfg.REPO_ROOT / "results/cross_domain/crossdomain_ai_weapons_model_b_per_image.csv")))
ci = json.load(open(_cfg.REPO_ROOT / "results/statistics/ci_metrics_config_a.json"))["cross_domain_ai_weapons"]
n = len(rows); assert n == 256
print(f"{'thr':5s} {'system':9s} {'count':>8s} {'point %':>8s} {'boot mean %':>11s} {'CI95 %':>16s}")
for t, tk in [("0.25", "0.25"), ("0.1", "0.1"), ("0.05", "0.05")]:
    c = {}
    for s in ["baseline", "pipeline"]:
        c[s] = sum(r[f"{s}_hit@{t}"] == "True" for r in rows)
        b = ci[s][tk]
        print(f"{t:5s} {s:9s} {c[s]:>4d}/{n} {100*c[s]/n:8.2f} {100*b['mean']:11.2f}   [{100*b['ci95_low']:.2f}, {100*b['ci95_high']:.2f}]")
    print(f"      relative reduction (point estimates): {100*(c['pipeline']-c['baseline'])/c['baseline']:.1f}%")
