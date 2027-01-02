# Reproducibility notes

This document records every setting that affects the results, where each value comes from, and what
could not be recovered. Each value is traced to a file in this repository or to an inspection of the
trained checkpoints. Dataset sources and licenses are listed in `README.md` (section Datasets).

## 1. Data splits

- **Unit of splitting: the video.** `scripts/data/split_videos.py` shuffles the 398 videos of the
  Ruiz-Santaquiteria dataset within each class with `random.Random(42)` and takes
  ⌊0.7 n⌋ / round(0.15 n) / remainder per class, i.e. **277 / 60 / 61** videos for
  train / val / test (`data/splits/splits.json`).
- Frames, the targeted subset and every classifier crop pool inherit the split of their source
  video. `verification/verify_video_split.py` checks that no video contributes frames or crops to
  more than one split (it needs the extracted frames and crops in the workspace).
- **Targeted subset** (`scripts/data/build_targeted_dataset.py`, manifest
  `data/targeted_dataset/selection_manifest.csv`). A COCO-pretrained YOLOv8s is run on every frame
  to find confusable objects (COCO classes cell phone, remote, backpack, baseball bat, book,
  handbag; `scripts/data/extract_confusable_frames.py`). Each frame is assigned to one category:

  | Category (identifier in code) | Definition | Sampling | Test frames |
  |---|---|---|---|
  | `confusion_sans_arme` | confusable object, no firearm annotation | 100 % | 471 |
  | `confusion_pure` | firearm annotation + confusable object | 100 % | 579 |
  | `armes_propres` | firearm annotation, no confusable object | ≈ 30 % | 905 |
  | `background_pur` | neither | ≈ 10 % | 403 |

  Test split total: **2,358 frames**. Detections are matched greedily (by decreasing confidence) to
  unused annotations of the same class at IoU ≥ 0.5; an unmatched detection is a false positive. The
  FPR of a category is the fraction of its frames with at least one false positive.

## 2. Detector (stage 1)

Source: `results/detector/args.yaml` and `results/detector/results.csv` (run `baseline_targeted_v1`).

| Setting | Value |
|---|---|
| Initialisation | COCO-pretrained `yolov8s.pt` |
| Library | Ultralytics 8.4.115, Python 3.10.19, PyTorch 2.5.1 |
| Epochs / batch / image size | 30 / 8 / 640 |
| Optimizer | AdamW, lr0 = 1e-3, lrf = 0.01 (final lr 1e-5), **linear** decay (`cos_lr: False`) |
| Warm-up / momentum / weight decay | 3 epochs / 0.937 / 5e-4 |
| Seed | 0, `deterministic: True` |
| Augmentation | Ultralytics defaults (mosaic 1.0 closed for the last 10 epochs, fliplr 0.5, HSV 0.015/0.7/0.4, translate 0.1, scale 0.5), AMP on |
| Hardware / time | RTX 3050 Ti Laptop GPU (4 GB); 30 epochs in 1.767 h (106 min) |
| Validation (best.pt, conf 0.001) | mAP50 0.923, mAP50-95 0.580 (Handgun 0.931, Machine_Gun 0.916) |
| Test (conf 0.001) | mAP50 0.9273, mAP50-95 0.6148 (`results/in_domain/fpr_stratified_summary.json`) |

The fourth decimal of mAP can change slightly between Ultralytics versions; a re-validation of
`best.pt` with Ultralytics 8.4.183 gave 0.9244 / 0.5819 on val and 0.92727 / 0.61484 on test.

## 3. Verification classifier (stage 2)

All values below are read directly from the original training scripts
`scripts/train/train_rehead_ensemble.py` (Models A, B, C) and
`scripts/train/train_rehead_classifier_v2.py` (variant v2), released in this repository, and
cross-checked against the training summaries (`results/classifier/`) and the checkpoints.

| Setting | Value | Evidence | Confidence |
|---|---|---|---|
| Backbone | ResNet18, ImageNet initialisation, all layers fine-tuned | checkpoint (`state_dict`, 122 tensors) | High |
| Head | `Dropout(0.5)` + `Linear(512, 2)` | checkpoint keys `fc.1.*` | High |
| Classes | index 0 = `false_positive`, index 1 = `true_gun` | evaluation code | High |
| Loss | cross-entropy with class weights [5.0, 1.0] (false_positive, true_gun) | training scripts (`CLASS_WEIGHTS`) | High |
| Input | crop with 20 % context padding, 224 × 224, ImageNet normalisation | evaluation code | High |
| Training pool | `data/classifier/metadata_balanced.csv`: 1,980 train crops (330 FP + 1,650 TP) and 1,206 val crops (201 FP + 1,005 TP) | `results/classifier/rehead_ensemble_model_b_summary.json` (`n_train = 1980`); exact rebuild by `verification/reproduce_balanced_pool.py` | High |
| Balancing | all FP crops kept; TP crops subsampled to 5 × FP per split with `DataFrame.sample(random_state=42)` | exact rebuild | High |
| Batch size | 32 | training scripts; BatchNorm `num_batches_tracked` = 248 = 4 epochs × ⌈1,980 / 32⌉ (and 434 = 7 × 62 for v2) | High |
| Optimizer / lr | AdamW, lr 1e-4 | `train_rehead_ensemble.py`, `train_rehead_classifier_v2.py` | High |
| Weight decay | 1e-3 (AdamW, decoupled) | training scripts | High |
| LR schedule | cosine annealing (`CosineAnnealingLR`, stepped once per epoch) over 25 epochs (T_max = 25); 20 for v2 | `train_rehead_ensemble.py`, `train_rehead_classifier_v2.py`; the lr logged in `rehead_classifier_v2_metrics.json` matches 1e-4 · ½(1 + cos(π t / 20)) | High |
| Augmentation | RandomHorizontalFlip (p = 0.5), ColorJitter (0.3 / 0.3 / 0.2), RandomAffine (±10°, translation 10 %), RandomErasing (p = 0.3); validation: resize + normalisation only | training scripts | High |
| Seed (Model B) | 42 (`random`, NumPy, PyTorch, CUDA and the DataLoader generator) | `train_rehead_ensemble.py` | High |
| Seed (v2) | not fixed; cuDNN determinism not enabled in either script, so re-training is not bit-reproducible | `train_rehead_classifier_v2.py` | High |
| Early stopping / selection | patience 5 on validation loss (min. improvement 1e-4); checkpoint with highest validation macro-F1 | training scripts | High |
| Epochs scheduled / run (Model B) | 25 scheduled; 6 run (early stopping), best at epoch 4 | script + `rehead_ensemble_model_b_summary.json` | High |
| Epochs scheduled / run (v2) | 20 scheduled; 8 run (early stopping), best at epoch 7 | script + `rehead_classifier_v2_summary.json` | High |

**Ablation variants.** The classifier variants compared in the reports differ in pool and weighting.
v1 (`train_rehead_classifier.py`) used the same class weights [5.0, 1.0] (5.0 on `false_positive`),
no dropout, weight decay 1e-4, lighter augmentation (horizontal flip and ColorJitter 0.2 / 0.2 only)
and cosine annealing over 30 epochs without early stopping. v2 introduced the setting above. v3 adds
the `rehead_extended` crops (full true-firearm pool, class weights [4.15, 1.0]). v4 recomputes the
false-positive class weight as the true_gun / false_positive ratio of its training pool; v5 restores
the fixed weights [5.0, 1.0]. **v4 and v5 add 87 false-positive crops cut from 59 AI Weapons images**
(`data/classifier/rehead_v4_metadata_ai_weapons_fp.csv`), so these two variants are not
cross-domain clean. Model B and v2, which are the variants used for every reported cross-domain
number, never saw AI Weapons images.

#### Script availability

All classifier training scripts are included in this repository under `scripts/train/`:
- `train_rehead_ensemble.py` — trained Models A, B and C (seeds 0, 42, 123)
- `train_rehead_classifier_v2.py` — trained variant v2 (no seed fixed)
- `train_rehead_classifier.py` (v1) and `train_rehead_classifier_v{3,4,5}.py` — the other ablation variants

In the original runs one epoch took roughly one minute on a single RTX 3050 Ti Laptop GPU
(estimated from file timestamps); Model B stopped after 6 epochs. Bit-for-bit reproduction of the
released Model B checkpoint would require cuDNN determinism, which the original script does not set;
the released checkpoint is therefore the reference for every evaluation number in the paper. As a
check, evaluating the released Model B checkpoint with the dataset and `evaluate()` code of
`train_rehead_ensemble.py` reproduces its validation confusion matrix [[123, 78], [144, 861]]
(macro-F1 0.7057) exactly.

## 4. Pipeline and evaluation

- The detector runs at conf 0.05 once; the results are cached (`results/in_domain/pipeline_raw_cache.json`,
  `results/cross_domain/crossdomain_raw_cache.json`). Every configuration is then applied to the
  cache, so CONFIG-A/B/C and the conservative variant are evaluated on exactly the same detections.
- **CONFIG-A** keeps a detection if `conf ≥ 0.25` and `P(false_positive) < 0.50`. The verifier does
  not change the score of a kept detection.
- **CONFIG-A-Conservative** additionally keeps every detection with `conf ≥ 0.75` without
  consulting the verifier (`scripts/eval/evaluate_conservative_pipeline.py`).
- **Bootstrap**: 1,000 resamples with replacement, `random.Random(42)`, 2.5 / 97.5 percentiles
  (`scripts/eval/bootstrap_ci_config_a.py`). Per-category FPRs resample frames within their category;
  global metrics resample all 2,358 test frames; cross-domain rates resample the 256 images (and,
  separately, the airsoft and toy subsets). A difference is called
  significant when the two 95 % intervals do not overlap.
- **Cross-domain**: an AI Weapons image counts as a false alarm if at least one detection is kept.

## 5. Which files are definitive

| Purpose | File |
|---|---|
| Point estimates CONFIG-A/B/C | `results/statistics/DEFINITIVE_PIPELINE_METRICS.json` |
| Baseline at several thresholds vs. pipeline | `results/statistics/definitive_comparison_q2_raw.json`, `pareto_v2_raw.json` |
| 95 % confidence intervals (CONFIG-A) | `results/statistics/ci_metrics_config_a.json` |
| Conservative variant | `results/statistics/conservative_metrics.json`, `conservative_crossdomain.json`, `wrongful_rejections.json` |
| Cross-domain counts | `results/cross_domain/crossdomain_ai_weapons_model_b_per_image.csv` |
| Inference cost | `results/statistics/inference_timings.csv` |

`results/in_domain/pipeline_v2_*` hold an earlier evaluation of the pipeline with the v2 classifier
at conf 0.05, kept for traceability.

## 6. Paths in data files

Absolute paths in the metadata files were rewritten to be relative to the workspace root defined in
`config.py`. They start with `video_temporal/`, `cross_domain/` or `ai_weapons/`. No other field
was changed. `verification/reproduce_balanced_pool.py` checks the two classifier metadata files
against each other.

## 7. Figure checksums and chain of custody for Figure 5

### Figure checksums

| Figure | File | MD5 |
|---|---|---|
| 1 | `figures/fig1_pipeline_diagram.png` | `3160c7ab5c35a8cb44f705753f0bf359` |
| 2 | `figures/fig2_classifier_ablation.png` | `8ed5d6c868f34551ab9738a3847ec9d2` |
| 3 | `figures/fig3_fpr_stratified.png` | `5e2fee064f3862f37aed2f944218c9a7` |
| 4 | `figures/fig4_cross_domain.png` | `eb82b5f2b53fa94b9b37628492e1a054` |
| 5 | `figures/fig5_pareto_tradeoff.png` | `3be9db70da5067b48d6847418a361919` |
| 6 | `figures/fig6_qualitative_examples.png` | `6fd29fd17e406c0f7f6681b3537a5172` |

### Chain of custody for Figure 5 (Pareto front)

```
Frozen detector and Model B checkpoints
  → results/in_domain/pipeline_raw_cache.json
       raw per-frame predictions on the 2,358 test frames
       (produced by scripts/pipeline/compare_thresholded_baseline.py;
        MD5 4ca00748272cd251a57e12b0ad4bada9)
  → results/statistics/baseline_sweep.json
       recall and mean FP-R of the baseline at every threshold from 0.25 to 0.75,
       CONFIG-A and CONFIG-A-Conservative
       (produced by scripts/baseline_sweep.py; MD5 aea2665b9754a04db7dd766c02b6fc54)
  → figures/fig5_pareto_tradeoff.png
       (produced by scripts/make_fig5_pareto.py from 12 of the thresholds;
        MD5 3be9db70da5067b48d6847418a361919)
```

The earlier four-threshold version of the figure (baselines at 0.10, 0.25, 0.50 and 0.75; MD5
`d7ce1e67b5619d2b49a5e6c5bd9782d5`) is produced by `scripts/figures/render_fig5_pareto_tradeoff.py`
from `DEFINITIVE_PIPELINE_METRICS.json`, `definitive_comparison_q2_raw.json`,
`conservative_metrics.json` and `pareto_v2_raw.json`; it is written to
`figures/fig5_pareto_four_thresholds.png` and is not shipped.

### Statistical result files

| File | Produced by | MD5 |
|---|---|---|
| `results/statistics/baseline_sweep.json` | `scripts/baseline_sweep.py` | `aea2665b9754a04db7dd766c02b6fc54` |
| `results/statistics/video_level_ci.json` | `scripts/video_level_ci.py` | `6d62124e2cd8ae00c8606bb0531aae61` |
| `results/statistics/mcnemar_video_level.json` | `scripts/mcnemar_video_level.py` | `4ecbb4042b728a4006d77cb3522feadc` |
| `results/statistics/fig6_qualitative_selection.json` | `scripts/make_fig6_qualitative.py` | `9d75fbecd17164846d0e5c01db254073` |

The first three read only `results/in_domain/pipeline_raw_cache.json` (MD5 `4ca00748272cd251a57e12b0ad4bada9`)
and `results/cross_domain/crossdomain_raw_cache.json` (MD5 `01f2379186f48f066a0be57281f5ac49`).
The Fig. 6 selection file is written together with Figure 6 from the cross-domain cache and six AI Weapons
images; it lists the file names, detections, verifier scores, crops and the display-only processing.

### Environment and commands

Figures 1, 2 and 4 were obtained byte-identically with matplotlib 3.11.2 (pip wheel, Python >= 3.11),
numpy 2.2.6 and the serif font resolving to Liberation Serif. Figures 3, 5 and 6 were obtained with Python 3.10.19,
matplotlib 3.10.8, numpy 2.2.6, torch 2.5.1, ultralytics 8.4.115, opencv-python 4.12.0 and the DejaVu Sans font (Figure 3: sans-serif font resolving to Liberation Sans). Another
matplotlib version or font gives figures with the same plotted content but a different MD5; the JSON
result files do not depend on the plotting environment.

```bash
pip install -r requirements.txt
python scripts/baseline_sweep.py
python scripts/video_level_ci.py
python scripts/mcnemar_video_level.py
python scripts/make_fig5_pareto.py
JCS_AI_WEAPONS_ROOT=<AI Weapons export> python scripts/make_fig6_qualitative.py   # needs the images
md5sum figures/fig5_pareto_tradeoff.png figures/fig6_qualitative_examples.png \
       results/statistics/{baseline_sweep,video_level_ci,mcnemar_video_level,fig6_qualitative_selection}.json
# expected: 3be9db70da5067b48d6847418a361919 (Fig. 5), 6fd29fd17e406c0f7f6681b3537a5172 (Fig. 6)
# and the MD5s of the table above
```

The Figure 5 embedded in the manuscript DOCX can be checked with:

```bash
unzip -p <manuscript.docx> word/media/image8.png | md5sum
# expected: 3be9db70da5067b48d6847418a361919
```

If the media are numbered differently, hash every file under `word/media/`: one of them must match.

The independent checks in `verification/` are run with:

```bash
python verification/verify_video_split.py          # needs the extracted frames and crops
python verification/reproduce_balanced_pool.py
python verification/crossdomain_image_counts.py
python verification/diag_modelb_memorization.py    # needs the classifier checkpoints and crops
python verification/paired_mcnemar_tests.py
```

Their outputs are in `verification/logs/`.

### Scope

- **Deterministic part.** Every step from the published raw cache to the result files and figures
  is deterministic and bit-identical.
- **Inference pass.** Re-running `scripts/pipeline/compare_thresholded_baseline.py` needs the frozen
  checkpoints and the Ruiz-Santaquiteria test frames, which are not distributed here. In another
  software environment, the re-run reproduces the cache up to GPU floating-point non-determinism:
  all 1,582 detections are recovered, but one detection (confidence 0.25001 vs 0.24993) falls on
  the other side of the 0.25 threshold. The published cache is therefore the reference input for
  every reported number.
- **Paired tests.** The McNemar tests of CONFIG-A against the baseline at 0.50 (in-domain per
  category, cross-domain overall and per replica subtype) are recomputed from the published caches
  by `verification/paired_mcnemar_tests.py` (exact two-sided binomial test, standard library only).
  These tests treat frames as independent. The clustered versions (Durkalski et al., 2003; sign-flip
  permutation within clips; binary per-clip McNemar), with clips or videos as clusters, are computed by
  `scripts/mcnemar_video_level.py`; the video-level bootstrap intervals by `scripts/video_level_ci.py`.
