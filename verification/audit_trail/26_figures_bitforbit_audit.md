# Audit 26 — Bit-for-bit audit of the six manuscript figures

- **Date:** 2026-12-22
- **Repository state audited:** commit `d0cbebc` (fresh clone)
- **Scope:** the six figures of the revised manuscript. Figures 2–5 were regenerated from the committed result files, and every displayed value was checked against its source JSON. The figures embedded in the submitted and revised manuscripts were compared.
- **Manuscripts compared:**
  - submitted manuscript of 2026-10-17;
  - revised manuscript, intermediate version v7.3.2 of 2026-12-22. Its embedded images are byte-identical to the final revised version (see [29_manuscript_integrity.md](29_manuscript_integrity.md)).

## 1. Regeneration of Figures 2–5

The renderers are CPU-only and read committed JSON files only.

```bash
python scripts/figures/render_fig2_classifier_ablation.py
python scripts/figures/render_fig3_fpr_stratified.py
python scripts/figures/render_fig4_cross_domain.py
python scripts/figures/render_fig5_pareto_tradeoff.py
md5sum figures/fig*.png
```

| Figure | File | MD5 (committed = regenerated with matplotlib 3.11.2) |
|---|---|---|
| 1 | `fig1_pipeline_diagram.png` (diagram, not data-driven) | `3160c7ab5c35a8cb44f705753f0bf359` |
| 2 | `fig2_classifier_ablation.png` | `8ed5d6c868f34551ab9738a3847ec9d2` |
| 3 | `fig3_fpr_stratified.png` | `bbcca7b5a3ea4b551db7cf8bac1d098f` |
| 4 | `fig4_cross_domain.png` | `eb82b5f2b53fa94b9b37628492e1a054` |
| 5 | `fig5_pareto_tradeoff.png` | `d7ce1e67b5619d2b49a5e6c5bd9782d5` |
| 6 | `fig6_qualitative_examples.png` | `b4fc6d8135e011eaf244c73dd531ed15` |

The PNG files carry the tag `Software: Matplotlib version3.11.2`. Results by environment:
- **matplotlib 3.11.2** (Python 3.11, numpy 2.2.6, both from pip; serif font resolved to Liberation Serif): the four regenerated files are **MD5-identical** to the committed files.
- **matplotlib 3.10.8:** plotted content identical, but the MD5 differs and the canvas is 1–15 px larger, for example 3,732 × 2,317 px instead of 3,731 × 2,315 px for Fig. 5.

`requirements.txt` therefore pins matplotlib 3.11.2 for Python ≥ 3.11.

## 2. Displayed values against source files

**Figure 2: classifier ablation.**
- Sources: `results/classifier/rehead_classifier_v1_val_metrics.json`, `rehead_classifier_v2_summary.json`, `ensemble_evaluation.json`.
- Values shown as FP recall / FP precision / macro F1:

| Configuration | Value |
|---|---|
| v1 | 0.418 / 0.656 / 0.717 |
| v2 | 0.552 / 0.541 / 0.728 |
| Model A | 0.522 / 0.568 / 0.729 |
| Model B | 0.612 / 0.461 / 0.706 |
| Model C | 0.517 / 0.528 / 0.714 |
| Ensemble (majority vote) | 0.537 / 0.568 / 0.733 |

All 18 labels match. **PASS.**

**Figure 3: stratified FP-R at confidence 0.25.**
- Sources: points from `results/statistics/definitive_comparison_q2_raw.json`; 95 % bootstrap CIs from `results/statistics/ci_metrics_config_a.json` (seed 42, 1,000 resamples).

| Category | Baseline | CONFIG-A |
|---|---|---|
| confusion without gun | 5.94 [4.03, 8.07] | 2.12 [0.85, 3.40] |
| confusion pure | 1.55 [0.69, 2.59] | 0.69 [0.17, 1.38] |
| clean weapons | 2.43 [1.44, 3.43] | 1.99 [1.10, 2.87] |
| pure background | 3.97 [2.23, 5.71] | 1.24 [0.25, 2.23] |

- The significance mark appears only on the single pair of disjoint intervals (confusion without gun). **PASS.**

**Figure 4: cross-domain (AI Weapons, 256 images).**
- Sources: `results/cross_domain/crossdomain_ai_weapons_model_b_summary.json` for counts; `ci_metrics_config_a.json["cross_domain_ai_weapons"]` for CIs.

| Threshold | Baseline | Pipeline | Reduction |
|---|---|---|---|
| 0.25 | 37/256 = 14.45 % [10.16, 19.14] | 17/256 = 6.64 % [3.52, 9.77] | −54.1 % |
| 0.10 | 59/256 = 23.05 % [18.36, 28.52] | 25/256 = 9.77 % [6.25, 13.67] | −57.6 % |
| 0.05 | 75/256 = 29.30 % [23.83, 34.77] | 34/256 = 13.28 % [9.76, 17.58] | −54.7 % |

All three interval pairs are disjoint. **PASS.**

**Figure 5: Pareto front.**
- Source: `results/statistics/pareto_v2_raw.json`.

| Configuration | (recall, mean FP-R) | Status |
|---|---|---|
| Baseline @0.10 | (0.877, 6.22 %) | dominated by @0.25 |
| Baseline @0.25 | (0.877, 3.48 %) | non-dominated |
| Baseline @0.50 | (0.864, 1.71 %) | non-dominated |
| Baseline @0.75 | (0.797, 0.66 %) | non-dominated |
| CONFIG-A | (0.839, 1.51 %) | non-dominated |
| CONFIG-A-Conservative | (0.872, 1.91 %) | non-dominated |

- The gold border and the dashed front line are applied exactly to the five non-dominated points listed in the JSON `pareto_front`. **PASS.**

## 3. Differences between the submitted and revised figures

| Figure | Submitted manuscript | Revised manuscript |
|---|---|---|
| 1, 6 | — | Unchanged (identical MD5) |
| 2 | Seven configurations (v1–v5, ensemble, Model B), although the caption announced six | The six configurations of the seed-variance study (v1, v2, Model A/B/C, ensemble), all values printed. v3–v5 metrics are unchanged in `results/classifier/`. |
| 3 | Three bars per category (including an earlier v2 verifier), no error bars although the caption mentioned CIs | Baseline vs CONFIG-A with 95 % bootstrap CIs. CONFIG-A values unchanged. |
| 4 | Cross-domain at 0.25 only, −54.0 % (rounding error), no CIs | Three thresholds, counts, CIs; −54.1 % = (17 − 37)/37 |
| 5 | Point labelled CONFIG-A at (0.849, 2.58 %), shown as dominated | CONFIG-A at (0.839, 1.51 %), non-dominated. (0.849, 2.58 %) are the coordinates of CONFIG-B (entry threshold 0.10); see [28_pareto_forensic_audit.md](28_pareto_forensic_audit.md). The other five points are unchanged. |

## 4. Verdict

- **Figures:** PASS. All data-driven figures are bit-for-bit reproducible from the repository with matplotlib 3.11.2, and every displayed value matches its source file.
- **Revised manuscript v7.3.2 tables:** FAIL at the time of this audit. Four confidence intervals in Tables 3–4 disagreed with Figures 3–4 and the repository:
  - [0.25, 2.48] instead of [0.25, 2.23];
  - [17.97, 28.13] instead of [18.36, 28.52];
  - [6.64, 13.67] instead of [6.25, 13.67];
  - [24.22, 34.77] instead of [23.83, 34.77].

  All four were corrected in the final revised manuscript (see audits 27 and 29).
