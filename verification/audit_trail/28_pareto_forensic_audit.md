# Audit 28 — Forensic reconstruction of Figure 5 (Pareto front)

- **Date:** 2026-12-22
- **Scope:**
  - why the submitted Figure 5 placed CONFIG-A at (0.849, 2.58 %);
  - whether the revised Figure 5, with CONFIG-A at (0.839, 1.51 %), is the deterministic output of the published code applied to unchanged raw predictions.
- **Isolation:** all regeneration was performed in an isolated workspace (`JCS_WORKSPACE` redirected), so that no original file could be overwritten.

## 1. Hypotheses tested

| ID | Hypothesis | Result |
|---|---|---|
| H-A | The submitted CONFIG-A point is real pipeline output for a *different configuration*, mislabelled | **Confirmed** |
| H-B | The submitted point comes from different or obsolete raw data | **Refuted**: the same raw cache reproduces both the submitted values (as CONFIG-B) and the revised values (as CONFIG-A) |
| H-C | The submitted values have no computational source | **Refuted** for the values. The submitted figure itself was drawn from the manuscript table rather than from a result file. |

## 2. What the submitted values are

Recomputed from the published cache with `scripts/eval/definitive_comparison_q2.py`:

| Configuration | Entry threshold | Mean FP-R | Recall | mAP50 | Detections |
|---|---|---|---|---|---|
| CONFIG-A (paper) | 0.25 | **1.511 %** | **0.8394** | 0.8376 | 1,293 |
| CONFIG-B | 0.10 | 2.580 % | 0.8486 | 0.8520 | 1,342 |
| CONFIG-C | 0.05 | 3.585 % | 0.8486 | 0.8613 | 1,381 |

The submitted Table 5 row "CONFIG-A" (2.58 %, 0.849, 0.8613, 1,342) combines:
- the mean FP-R, recall and detection count of **CONFIG-B**;
- the mAP50 of **CONFIG-C**.

Every number has a computational source; only the label was wrong.

## 3. How the mislabel arose

Dates are from 2026. Commits marked *(private)* are in the authors' working repository, which is not public; the corresponding result files are published here.

| Date | Event |
|---|---|
| 08-19 | Detector and Model B classifier trained; checkpoints frozen |
| 08-22 12:24 | `scripts/pipeline/compare_thresholded_baseline.py` performs the single inference pass and writes `pipeline_raw_cache.json`. Its secondary summary labels the entry-threshold-0.10 configuration (CONFIG-B) as "pipeline": 2.58 % / 0.8486 / 1,342. |
| 08-22 (same day) | An early manuscript draft copies this summary under the generic label "pipeline". |
| 08-22 12:59 | The inconsistent pipeline definition is identified and documented. The definitive CONFIG-A metrics (1.511 % / 0.8394, non-dominated) are computed and committed (private commit `d187468`). These are the files now published as `results/statistics/DEFINITIVE_PIPELINE_METRICS.json` and `definitive_comparison_q2_raw.json`. |
| 08-22 → 08-30 | Later drafts update the headline confidence interval to CONFIG-A, but the trade-off table and figure keep the stale "pipeline" row. |
| 08-30 18:00 | Correct Pareto data, with CONFIG-A non-dominated, and the Conservative variant are committed (private commit `016071e`). These are now `results/statistics/pareto_v2_raw.json` and `conservative_metrics.json`. |
| 10-17 | The stale row is relabelled "CONFIG-A" in the submitted manuscript, and Figure 5 is redrawn from that table. No script in the authors' working directory produces the submitted Figure 5 image. |
| 12-20 | This public repository is created; Figures 2–5 are regenerated from the result files. |
| 12-22 | The revised manuscript embeds the regenerated Figure 5, MD5 `d7ce1e67b5619d2b49a5e6c5bd9782d5`. |

Conclusion: the error was a labelling and transcription error in manuscript preparation. The correct values were in version control seven weeks before submission.

## 4. Reproduction of the corrected Figure 5 from the raw cache

```bash
# isolated workspace containing only the raw cache and the canonical CI file
export JCS_WORKSPACE=<scratch>
mkdir -p $JCS_WORKSPACE/video_temporal/{experiments,docs,data,figures}
cp results/in_domain/pipeline_raw_cache.json      $JCS_WORKSPACE/video_temporal/experiments/
cp results/statistics/ci_metrics_config_a.json    $JCS_WORKSPACE/video_temporal/data/
python scripts/eval/definitive_pipeline_evaluation.py
python scripts/eval/definitive_comparison_q2.py
python scripts/eval/evaluate_conservative_pipeline.py
python scripts/figures/render_pareto_v2.py
md5sum $JCS_WORKSPACE/video_temporal/{docs,data}/*.json
```

| Regenerated file | MD5 | Committed version | Match |
|---|---|---|---|
| `DEFINITIVE_PIPELINE_METRICS.json` | `b6a63ad58a2d…` | 2026-08-22 (private `d187468`); `results/statistics/` | bit-identical |
| `definitive_comparison_q2_raw.json` | `6704ad0f449c…` | 2026-08-22 (private `d187468`); `results/statistics/` | bit-identical |
| `conservative_metrics.json` | `d138f246d290…` | 2026-08-30 (private `016071e`); `results/statistics/` | bit-identical |
| `pareto_v2_raw.json` | `f422d1103ac5…` | 2026-08-30 (private `016071e`); `results/statistics/` | bit-identical |
| `figures/fig5_pareto_tradeoff.png` (via `render_fig5_pareto_tradeoff.py`) | `d7ce1e67b5619d2b49a5e6c5bd9782d5` | repository and revised manuscript | bit-identical |

The six plotted coordinates (recall, mean FP-R):

| Configuration | Recall | Mean FP-R |
|---|---|---|
| Baseline @0.10 | 0.8772 | 6.219 % |
| Baseline @0.25 | 0.8772 | 3.475 % |
| Baseline @0.50 | 0.8645 | 1.707 % |
| Baseline @0.75 | 0.7971 | 0.656 % |
| CONFIG-A | 0.8394 | 1.511 % |
| CONFIG-A-Conservative | 0.8719 | 1.909 % |

A manual edit to the figure or to any intermediate file would break this MD5 chain.

## 5. Integrity of the raw files

| File | MD5 | Original file last modified (2026) |
|---|---|---|
| `results/in_domain/pipeline_raw_cache.json` | `4ca00748272cd251a57e12b0ad4bada9` | 08-22 12:24:59 |
| `results/cross_domain/crossdomain_raw_cache.json` | `01f2379186f48f066a0be57281f5ac49` | 08-30 17:54:27 |
| `results/in_domain/pipeline_model_b_per_frame.csv` | `997684b8dafe283e48c46f4597ddd3d8` | 08-19 13:02:29 |
| Detector checkpoint (not distributed) | `070138ad255f762ae272d8276553cc0b` | 08-19 01:54:26 |
| Model B checkpoint (not distributed) | `ed4aab7c66c660ad45c832aa24f842fd` | 08-19 12:49:18 |

- The original per-frame CSV uses CRLF line endings (MD5 `b25395fb…`). The published copy uses LF; its content is identical.
- An independent backup copy of the working directory holds byte-identical files with the same modification times.
- The caches were not under version control, so no hash recorded before submission exists. Their integrity is established because the JSON outputs that were committed in August 2026 are regenerated **bit-identically** from them (section 4). A modified cache could not reproduce those files.

## 6. Re-running the inference pass

`scripts/pipeline/compare_thresholded_baseline.py` was re-run on the 2,358 test frames with the frozen checkpoints in a different software environment (PyTorch 2.14.1 + CUDA 13.2, Ultralytics 8.4.183, rather than the versions in `requirements.txt`). Compared with the published cache:

| Check | Result |
|---|---|
| Frames, order, categories, ground truth | identical (2,358) |
| Detections | identical count, 1,582 = 1,582; no class change |
| Box coordinates | max difference 0.77 px |
| Detector confidence | max difference 0.0018 |
| P(false_positive) | max difference 0.087; no decision changes at 0.50 |
| Threshold flips | 1 detection, on a pure-background frame: confidence 0.25001 → 0.24993, crossing the 0.25 boundary |
| Effect of that flip | baseline@0.25 mean FP-R 3.475 → 3.413 %; CONFIG-A 1.511 → 1.449 % (recall 0.8394 → 0.8395) |

The cache is therefore reproducible up to GPU floating-point non-determinism, not bit for bit. Using the published cache as the reference input makes every downstream number and figure bit-reproducible (section 4). The single boundary flip does not change any conclusion: CONFIG-A remains non-dominated.

## 7. Verdict

**PASS.**
- The submitted-figure discrepancy is fully explained (H-A) and confined to manuscript preparation.
- The revised Figure 5 is the deterministic output of the published scripts applied to raw predictions that predate submission and are unchanged.
