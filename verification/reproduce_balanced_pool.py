"""Reproduce rehead/metadata_balanced.csv from rehead/metadata.csv.

The original script is not shipped; this re-implementation reproduces
the same classifier training pool from raw metadata. It keeps every
false-positive crop and subsamples true-firearm crops to 5x the FP count within
each split, with pandas DataFrame.sample(random_state=42) (NumPy RandomState(42)).
It asserts that the result is the same crop set as the archived balanced file.
"""
import random
import numpy as np
import pandas as pd
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import config as _cfg

random.seed(42); np.random.seed(42)
ROOT = str(_cfg.REPO_ROOT / "data" / "classifier")
RATIO = 5

full = pd.read_csv(f"{ROOT}/metadata.csv")
archived = pd.read_csv(f"{ROOT}/metadata_balanced.csv")

parts = []
for split in ["train", "val"]:
    fp = full[(full.split == split) & (full.label == 0)]
    tp = full[(full.split == split) & (full.label == 1)]
    parts += [fp, tp.sample(n=RATIO * len(fp), random_state=42)]
rebuilt = pd.concat(parts)

for split in ["train", "val"]:
    for label, name in [(0, "false_positive"), (1, "true_firearm")]:
        a = set(archived[(archived.split == split) & (archived.label == label)].crop_path)
        b = set(rebuilt[(rebuilt.split == split) & (rebuilt.label == label)].crop_path)
        n_full = ((full.split == split) & (full.label == label)).sum()
        assert a == b, f"mismatch {split}/{name}"
        print(f"{split:5s} {name:14s}: full pool {n_full:5d} -> balanced {len(b):5d}  (identical to archived file)")
print("OK: metadata_balanced.csv is exactly reproduced (TP subsampled to 5:1, random_state=42).")
