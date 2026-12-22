# Audit trail

This directory records the verification audits performed on 2026-12-22, before the revised manuscript (JCS 9936) was resubmitted. Each file gives:
- the scope;
- the exact commands run;
- the results (MD5 hashes, values);
- a PASS/FAIL verdict.

A summary is given in [`../../AUDIT_TRAIL.md`](../../AUDIT_TRAIL.md).

| File | Subject | Verdict |
|---|---|---|
| [26_figures_bitforbit_audit.md](26_figures_bitforbit_audit.md) | Bit-for-bit regeneration of the figures; every displayed value checked against its source JSON; submitted vs revised figures | PASS (figures) |
| [27_tables_values_audit.md](27_tables_values_audit.md) | About 118 table cells and 139 distinct prose values checked against the repository; origin of four superseded CIs | PASS after corrections C1–C5, P1–P3 |
| [28_pareto_forensic_audit.md](28_pareto_forensic_audit.md) | Forensic reconstruction of Figure 5: origin of the submitted CONFIG-A coordinates; MD5 chain from the raw cache to the figure; integrity of raw files; re-run of the inference pass | PASS |
| [29_manuscript_integrity.md](29_manuscript_integrity.md) | Final revised DOCX: embedded figures, corrections and residual values | PASS |
| [30_repo_finalization.md](30_repo_finalization.md) | Repository finalisation (commit `36835b4`): audit trail, cache-producing script, matplotlib pin, contamination checks | PASS |
| [31_literature_positioning_audit.md](31_literature_positioning_audit.md) | Verbatim published results of prior work for the positioning table (Table 6) | PASS |
| [32_bibliographic_crossref_audit.md](32_bibliographic_crossref_audit.md) | All 33 references checked against Crossref/DataCite; 6 corrected, 14 completed | PASS after correction |
| [34_v7_4_1_integrity_audit.md](34_v7_4_1_integrity_audit.md) | Revised manuscript v7.4.1: figures, bibliography, in-text citations, Table 6, new text | PASS after correction |

## Chain of custody

```
frozen checkpoints (2026-08-19)
  └─ scripts/pipeline/compare_thresholded_baseline.py      single GPU inference pass
       └─ results/in_domain/pipeline_raw_cache.json         MD5 4ca00748272cd251a57e12b0ad4bada9
            ├─ scripts/eval/definitive_pipeline_evaluation.py  → results/statistics/DEFINITIVE_PIPELINE_METRICS.json
            ├─ scripts/eval/definitive_comparison_q2.py        → results/statistics/definitive_comparison_q2_raw.json
            ├─ scripts/eval/evaluate_conservative_pipeline.py  → results/statistics/conservative_metrics.json
            └─ scripts/figures/render_pareto_v2.py             → results/statistics/pareto_v2_raw.json
                 └─ scripts/figures/render_fig5_pareto_tradeoff.py → figures/fig5_pareto_tradeoff.png
                                                                     MD5 d7ce1e67b5619d2b49a5e6c5bd9782d5
                                                                     = word/media/image8.png in the revised DOCX
```

- From the published cache onwards, every step is deterministic and bit-reproducible with matplotlib 3.11.2.
- The inference pass reproduces the cache up to GPU floating-point non-determinism: one detection out of 1,582 lies exactly on the 0.25 confidence boundary. See audit 28, section 6.
