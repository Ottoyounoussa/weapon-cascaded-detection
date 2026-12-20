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

**The training script of the classifier was lost.** The values below were recovered from the
archived training report (`docs/COMPARISON_ENSEMBLE.md`), the training summaries
(`results/classifier/`) and an inspection of the checkpoints. The confidence column says how
firmly each value is established.

| Setting | Value | Evidence | Confidence |
|---|---|---|---|
| Backbone | ResNet18, ImageNet initialisation, all layers fine-tuned | checkpoint (`state_dict`, 122 tensors) | High |
| Head | `Dropout(0.5)` + `Linear(512, 2)` | checkpoint keys `fc.1.*` | High |
| Classes | index 0 = `false_positive`, index 1 = `true_gun` | evaluation code | High |
| Loss | cross-entropy with class weights [5.0, 1.0] (false_positive, true_gun) | classifier reports | High |
| Input | crop with 20 % context padding, 224 × 224, ImageNet normalisation | evaluation code | High |
| Training pool | `data/classifier/metadata_balanced.csv`: 1,980 train crops (330 FP + 1,650 TP) and 1,206 val crops (201 FP + 1,005 TP) | `results/classifier/rehead_ensemble_model_b_summary.json` (`n_train = 1980`); exact rebuild by `verification/reproduce_balanced_pool.py` | High |
| Balancing | all FP crops kept; TP crops subsampled to 5 × FP per split with `DataFrame.sample(random_state=42)` | exact rebuild | High |
| Batch size | 32 | BatchNorm `num_batches_tracked` = 248 = 4 epochs × ⌈1,980 / 32⌉ (and 434 = 7 × 62 for v2) | High |
| Optimizer / lr | Adam-family, lr ≈ 1e-4 | per-step weight displacement ≈ 1e-4 across layers | Medium |
| Weight decay | 1e-3 | classifier reports | High |
| Augmentation | ColorJitter, RandomAffine, RandomErasing (parameters not recorded) | classifier reports | High (presence) |
| Horizontal flip, LR schedule | not recorded | — | Unknown |
| Early stopping / selection | patience 5 on validation loss; checkpoint with best validation macro-F1 | summaries and history | High |
| Seed / epochs (Model B) | 42; 6 epochs run, best at epoch 4 | `rehead_ensemble_model_b_summary.json` | High |

**Ablation variants.** The classifier variants compared in the reports differ in pool and weighting.
v1 used inverted class weights (5.0 on `true_gun`), no dropout, weight decay 1e-4, lighter
augmentation and 30 epochs without early stopping. v2 introduced the setting above. v3 adds the
`rehead_extended` crops. **v4 and v5 add 87 false-positive crops cut from 59 AI Weapons images**
(`data/classifier/rehead_v4_metadata_ai_weapons_fp.csv`), so these two variants are not
cross-domain clean. Model B and v2, which are the variants used for every reported cross-domain
number, never saw AI Weapons images.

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
