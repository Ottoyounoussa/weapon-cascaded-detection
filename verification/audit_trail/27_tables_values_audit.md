# Audit 27 — Numerical values of the manuscript against the repository

- **Date:** 2026-12-22
- **Scope:** three-way comparison between the authors' original result files, the revised manuscript and this public repository.
- **Method:** every numeric table cell and every decimal or percentage value in the prose was extracted from the manuscript (`word/document.xml`) and searched in the repository JSON files.
- **Manuscript text scanned:** revised version v7.3.2 with corrections C1–C5 applied. The final version was verified separately in [29_manuscript_integrity.md](29_manuscript_integrity.md).

## 1. Repository against original result files

Every statistics, in-domain and cross-domain JSON file under `results/` is byte-identical (SHA-1) to the corresponding file in the authors' original working directory. **PASS.**

## 2. Corrections C1–C5 against the canonical CI file

Canonical source: `results/statistics/ci_metrics_config_a.json`, produced by `scripts/eval/bootstrap_ci_config_a.py` (`random.Random(42)`, 1,000 resamples).

| # | Location | v7.3.2 | Canonical value | JSON key |
|---|---|---|---|---|
| C1 | Table 3, pure background, pipeline CI | [0.25, 2.48] | **[0.25, 2.23]** | `in_domain.pipeline.fpr_by_category.background_pur["0.25"]` |
| C2 | Table 4, @0.10 baseline CI | [17.97, 28.13] | **[18.36, 28.52]** | `cross_domain_ai_weapons.baseline["0.1"]` |
| C3 | Table 4, @0.10 pipeline CI | [6.64, 13.67] | **[6.25, 13.67]** | `cross_domain_ai_weapons.pipeline["0.1"]` |
| C4 | Table 4, @0.05 baseline CI | [24.22, 34.77] | **[23.83, 34.77]** | `cross_domain_ai_weapons.baseline["0.05"]` |
| C5 | Fig. 5 caption | (FP-R, recall) order | (recall, FP-R) order: CONFIG-A (0.839, 1.51 %), Conservative (0.872, 1.91 %) | `pareto_v2_raw.json` |

### Origin of the four superseded intervals

None of the four was invented.
- **C3:** this is the value of an earlier CI file computed by mistake for CONFIG-B (entry threshold 0.10), which was superseded by `ci_metrics_config_a.json`.
- **C2 and C4:** reproduced exactly by a percentile bootstrap on the same data with a different random stream (`np.random.seed(42)` followed by `np.random.choice`, 1,000 resamples).
- **C1:** reproduced by several other non-canonical random streams.

In all four cases the canonical stream is the one published in the repository, and the final manuscript uses it.

## 3. Full scan

**Tables: about 118 numeric cells.**

| Table | Content | Result |
|---|---|---|
| 1 | Per-category FP-R at 0.25 with CIs, 0.10, 0.05 (20 values) | PASS |
| 2 | Classifier metrics (18 values + FP pool and weights) | PASS |
| 3 | Stratified FP-R with CIs (16 values + 4 significance flags) | PASS after C1 |
| 4 | Cross-domain (18 values + 3 reductions) | PASS after C2–C4 |
| 5 | Pareto table (28 values) | PASS |
| 6 | "Ours" row: mAP50 0.8376 [0.8214, 0.8582] | PASS (other rows are literature values) |

Sources:
- Tables 1, 2 and 5: `definitive_comparison_q2_raw.json`, `ci_metrics_config_a.json`, `pipeline_model_b_summary.json`, `rehead_classifier_v1_val_metrics.json`, `rehead_classifier_v2_summary.json`, `ensemble_evaluation.json`.
- Table 5 also uses `conservative_metrics.json` (0.8715, 1,349 detections).

**Prose: 360 percentage or decimal tokens (139 distinct values).**
- 129 distinct values match a repository JSON directly.
- The other 10:

| Value | Classification |
|---|---|
| 64.3 % / 64 % | Derived: (5.94 − 2.12)/5.94 |
| 42.3 % | Derived: 33/78 (`missed_fp_stats.json`) |
| 10.26 % | Derived: 12/117 |
| 6 % overhead | Derived: `inference_timings.csv` (GPU +6.0 %) |
| 0.9902 | External: literature value |
| McNemar p = 0.096; [1.69, 4.46]; [5.86, 13.28] | Derived: post-review paired analyses on the published caches. Scripts not included in this repository. |
| 0.923 / 0.580 (detector validation) | Final validation run of the detector. `results.csv` gives 0.922/0.580 at epoch 30, so it is traceable only to ±0.001 from the repository. |
| 13.8 % / 46.6 % | Dataset-construction statistics, not included as a source file in this repository |

**Integers:** 68 distinct integers were checked in context, for example the split 277/60/61 videos, 398 = 141/139/118, the crop counts, 78/53/47 and 65 → 16. **PASS.**

### Prose divergences found by the scan

These were corrected in the final manuscript; see audit 29.

| # | v7.3.2 text | Correct value |
|---|---|---|
| P1 | Conservative variant: "from 2.12% to 2.94%" and "from 6.64% to 7.07%". These are bootstrap means. | Point estimates **2.97 %** (14/471) and **7.03 %** (18/256) |
| P2 | "Variant v3 (…, 1,485 training crops)" | "1,485 **false-positive** training crops" (v3 `n_train` = 7,655) |
| P3 | "baseline@0.50 at approximately 2.97%" | "2.97%" (exact: 14/471) |

## 4. Methodological consistency

- In all tables and in Figures 3–5:
  - the central value is the point estimate (`definitive_comparison_q2_raw.json`, `*_summary.json`, `pareto_v2_raw.json`);
  - the interval is the percentile bootstrap from `ci_metrics_config_a.json`.
- The 66 bootstrap means in the CI files were searched in the manuscript text. Only the two Conservative values of P1 appeared as central values, and both were corrected.

## 5. Verdict

**PASS with minor corrections (P1–P3).** No headline number was affected:
- 5.94 % → 2.12 %;
- 14.45 % → 6.64 %;
- −54.1 %;
- the Pareto status of CONFIG-A.
