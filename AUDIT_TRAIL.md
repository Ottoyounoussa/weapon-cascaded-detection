# Audit Trail and Reproducibility Certificate

## Scope

This document records the chain of custody and the reproducibility of the six figures and of the numerical values reported in the companion manuscript, *JCS 9936, "Cascaded YOLOv8s and ResNet18 with Hard Negative Mining for False Alarm Reduction on Confusable Objects in Firearm Detection"*.

The detailed audits, with commands and results, are in [`verification/audit_trail/`](verification/audit_trail/).

**Repository name.** Previously named `weapon-video-temporal`; renamed in December 2026 to better reflect the cascaded architecture that is the paper's main contribution. GitHub redirects the old URL to the new one.

## Summary of verdicts (audits of 2026-12-22)

| Audit | Subject | Verdict |
|---|---|---|
| 26 | Figures 2–5 regenerated from committed results: MD5-identical; every displayed value matches its JSON source | PASS |
| 27 | About 118 table cells and 139 distinct prose values checked against the repository; nine corrections applied in the revision | PASS |
| 28 | Figure 5: origin of the submitted CONFIG-A coordinates identified; MD5 chain from raw cache to figure | PASS |
| 29 | Final revised DOCX: embedded figures byte-identical to `figures/`; all corrections present; no superseded value | PASS |
| 30 | Companion repository finalisation: audit trail, cache-producing script, matplotlib pin, contamination checks | PASS |
| 31 | Published results of prior work quoted verbatim for the positioning table (Table 6) | PASS |
| 32 | All 33 references verified against Crossref/DataCite; 6 entries corrected, 14 completed | PASS after correction |
| 34 | Revised manuscript v7.4.1: figures byte-identical, bibliography and Table 6 corrections complete, no numerical regression; one wording error fixed in v7.4.2 | PASS after correction |

## Audit logs

See [`verification/audit_trail/`](verification/audit_trail/) for the systematic audits performed on the manuscript:

- `26_figures_bitforbit_audit.md`: MD5 verification of the six scientific figures
- `27_tables_values_audit.md`: scan of about 118 table cells and 139 distinct prose values
- `28_pareto_forensic_audit.md`: forensic reconstruction of the history of Figure 5
- `29_manuscript_integrity.md`: integrity of the revised DOCX
- `30_repo_finalization.md`: companion repository finalisation
- `31_literature_positioning_audit.md`: published numbers of prior work used in Table 6
- `32_bibliographic_crossref_audit.md`: Crossref/DataCite verification of all 33 references
- `34_v7_4_1_integrity_audit.md`: integrity of revised manuscript v7.4.1 (figures, bibliography, citations, Table 6, new text)

## Chain of custody for Figure 5 (Pareto front)

```
Frozen detector and Model B checkpoints (2026-08-19)
  → results/in_domain/pipeline_raw_cache.json
       raw per-frame predictions on the 2,358 test frames (written 2026-08-22, unchanged since;
       produced by scripts/pipeline/compare_thresholded_baseline.py)
  → results/statistics/{DEFINITIVE_PIPELINE_METRICS, definitive_comparison_q2_raw,
                        conservative_metrics, pareto_v2_raw}.json
       produced by scripts/eval/definitive_pipeline_evaluation.py,
       scripts/eval/definitive_comparison_q2.py,
       scripts/eval/evaluate_conservative_pipeline.py,
       scripts/figures/render_pareto_v2.py;
       bit-identical to the versions committed by the authors in August 2026
  → figures/fig5_pareto_tradeoff.png
       produced by scripts/figures/render_fig5_pareto_tradeoff.py
       MD5 d7ce1e67b5619d2b49a5e6c5bd9782d5
```

The submitted manuscript placed CONFIG-A at (recall 0.849, mean FP-R 2.58 %). These are the coordinates of CONFIG-B (entry threshold 0.10), mislabelled during manuscript preparation. The same raw cache yields CONFIG-A at (0.839, 1.51 %), which is non-dominated. See [`verification/audit_trail/28_pareto_forensic_audit.md`](verification/audit_trail/28_pareto_forensic_audit.md).

## Reproduction

```bash
pip install -r requirements.txt   # Python >= 3.11 for byte-identical figures (matplotlib 3.11.2)
python scripts/figures/render_fig5_pareto_tradeoff.py
md5sum figures/fig5_pareto_tradeoff.png
# expected: d7ce1e67b5619d2b49a5e6c5bd9782d5
```

Byte-identical figures were obtained with:
- matplotlib 3.11.2 (pip wheel) and numpy 2.2.6;
- the serif font resolving to Liberation Serif.

A different matplotlib version or font gives figures with the same plotted content but a different MD5.

The full chain from the raw cache is reproduced in a scratch workspace with the commands listed in [`verification/audit_trail/28_pareto_forensic_audit.md`](verification/audit_trail/28_pareto_forensic_audit.md), section 4.

## Reviewer verification of the manuscript figure

```bash
unzip -p <revised-manuscript>.docx word/media/image8.png | md5sum
# expected: d7ce1e67b5619d2b49a5e6c5bd9782d5
```

Verified on revised manuscripts v7.3.4 (audit 29) and v7.4.1 (audit 34). If later versions renumber their embedded media, hash all files under `word/media/`; one of them must match.

## Known limitations

- **Inference pass.** Re-running `scripts/pipeline/compare_thresholded_baseline.py` requires:
  - the frozen checkpoints, which are not distributed;
  - the Ruiz-Santaquiteria test frames.

  In a different software environment it reproduces the cache up to GPU floating-point non-determinism: all 1,582 detections are recovered, and one detection (confidence 0.25001 vs 0.24993) crosses the 0.25 threshold. The published cache is therefore the reference input for all reported numbers.
- **Raw caches.** The caches were not under version control before submission. Their integrity rests on the bit-identical regeneration of result files committed in August 2026.
- **Post-review statistics.** The paired analyses quoted in the response to reviewers (McNemar tests, baseline@0.50 intervals) were computed on the published caches; their scripts are not included.
