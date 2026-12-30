# Cascaded YOLOv8s + ResNet18 verification for false-alarm reduction on confusable objects in firearm detection

> Previously named `weapon-video-temporal`; renamed in December 2026 to better reflect the cascaded architecture that is the paper's main contribution. GitHub redirects the old URL to the new one.

## Note on numerical values

All numerical values in this repository (confidence intervals, mAP scores, 
hyperparameters) correspond to the manuscript submitted to the Journal of 
Computer Science. Where another document gives a different value, the values 
here and in the manuscript take precedence.

Code, metadata and result files for a two-stage firearm detector:

1. **Detector** — a COCO-pretrained YOLOv8s fine-tuned on a *confusable-object targeted* subset of the
   Ruiz-Santaquiteria firearm video dataset (two classes: `Handgun`, `Machine_Gun`).
2. **Verifier** — a ResNet18 binary classifier trained on the detector's own false positives
   (hard negative mining). Each detection with YOLO confidence ≥ 0.25 is cropped with 20 % context
   padding, resized to 224 × 224, and rejected if P(false_positive) ≥ 0.50.

The verifier is a **boolean filter**: a kept detection keeps its YOLO score, and all ranking metrics
(mAP, precision, recall) use that score alone.

| Configuration | Rule | Status |
|---|---|---|
| **CONFIG-A** (definitive) | keep if `conf ≥ 0.25` **and** `P(FP) < 0.50` | main result |
| **CONFIG-A-Conservative** | keep if `conf ≥ 0.25` **and** (`conf ≥ 0.75` **or** `P(FP) < 0.50`) | recall-preserving variant |
| CONFIG-B / CONFIG-C | same filter with entry threshold 0.10 / 0.05 | reported for comparison only |

## Main results (test split, 2,358 frames from 61 clips; video-level percentile bootstrap, 1,000 resamples, seed 42)

| Metric | Baseline YOLOv8s @ 0.25 | CONFIG-A |
|---|---|---|
| FPR `confusion_sans_arme` = *confusion_without_gun* (confusable object, no firearm; n = 471) | 5.94 % [3.04, 11.02] | 2.12 % [0.70, 4.11] |
| FPR `confusion_pure` = *confusion_pure* (firearm + confusable object; n = 579) | 1.55 % [0.32, 3.11] | 0.69 % [0.00, 1.72] |
| FPR `armes_propres` = *clean_firearms* (firearm, no confusable object; n = 905) | 2.43 % [0.82, 4.39] | 1.99 % [0.38, 3.93] |
| FPR `background_pur` = *pure_background* (neither; n = 403) | 3.97 % [2.08, 6.23] | 1.24 % [0.26, 2.33] |
| mAP50 | 0.8809 [0.7990, 0.9456] | 0.8376 [0.7583, 0.9034] |
| Precision / Recall | 0.9600 / 0.8772 | 0.9736 / 0.8394 |

Cross-domain (AI Weapons, 256 photographs of firearm replicas, every detection is a false alarm):
image-level false-alarm rate at confidence 0.25 goes from **14.45 % [10.16, 19.14]** to
**6.64 % [3.52, 9.77]** (37 → 17 images, −54.1 %). Against the baseline at confidence 0.50
(25/256 = 9.77 %) the reduction is −32 % (13 images flagged only by the baseline, 5 only by
CONFIG-A; exact McNemar p = 0.096), see `verification/paired_mcnemar_tests.py`.

Baseline threshold sweep (`results/statistics/baseline_sweep.json`, Fig. 5): a tuned confidence
threshold on the baseline alone matches or exceeds CONFIG-A in-domain; thresholds 0.56 to 0.64 strictly
dominate it on mean FP-R and recall. CONFIG-A-Conservative matches the baseline at 0.44 in-domain
(mean FP-R 1.91 % vs 2.13 %, recall 0.872 vs 0.873; clustered McNemar p = 0.87) and reduces the AI Weapons
false-alarm images from 29 to 18 (exact McNemar p = 0.027).

Point estimates come from `results/statistics/DEFINITIVE_PIPELINE_METRICS.json` and
`definitive_comparison_q2_raw.json`; intervals from `results/statistics/video_level_ci.json`
(frame-level intervals, which ignore the clustering of frames within clips, are kept in
`ci_metrics_config_a.json`).
Category identifiers are kept as they appear in the code and data files; the names used in the
paper are given in italics.

## Repository layout

```
config.py              path configuration (all scripts read their roots from here)
configs/               YOLO dataset definition for the targeted subset; classifier crop-dataset definition
scripts/data/          video split, frame extraction, annotation conversion, targeted subset, hard negatives,
                       classifier crop dataset (generate_rehead_dataset.py, extract_ai_weapons_fp.py)
scripts/train/         detector fine-tuning (Ultralytics) and classifier training (ResNet18 ensemble and v1–v5 variants)
scripts/eval/          stratified FPR, full pipeline, CONFIG-A/B/C, conservative variant, cross-domain, bootstrap, timing, error analysis,
                       classifier threshold sweep and ensemble evaluation
scripts/figures/       earlier Pareto/trade-off figures, earlier in-domain qualitative figure (selection + rendering)
scripts/               baseline_sweep.py, video_level_ci.py, mcnemar_video_level.py (statistical analyses),
                       make_fig5_pareto.py (Fig. 5), make_fig6_qualitative.py (Fig. 6)
verification/          independent checks (video-disjoint splits, balanced crop pool, cross-domain counts, classifier fit,
                       paired McNemar tests against the baseline at 0.50)
verification/logs/     result logs of the verification scripts (e.g., verify_video_split.log ending with "ALL ASSERTIONS PASSED")
REPRODUCIBILITY.md     reproducibility notes: environment, figure checksums,
                       chain of custody for Figure 5, verification commands
data/                  split definition, targeted-subset manifest, classifier crop metadata, AI Weapons manifest (relative paths)
results/               reference outputs: statistics, per-frame/per-image results, raw inference caches, detector training log, classifier summaries
docs/                  archived training report of the final classifier (Model B, ensemble comparison) and the crop-dataset generation report (REHEAD_DATASET_REPORT.md)
figures/               Fig. 1 pipeline diagram, Fig. 2 classifier ablation, Fig. 3 stratified FPR,
                       Fig. 4 cross-domain FPR, Fig. 5 Pareto trade-off, Fig. 6 cross-domain qualitative examples
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Experiments were run with Python 3.10.19, PyTorch 2.5.1 (CUDA) and Ultralytics 8.4.115 on a single
NVIDIA RTX 3050 Ti Laptop GPU (4 GB).

All scripts resolve their paths through `config.py`. By default they expect a `workspace/` folder at
the repository root (git-ignored); set `JCS_WORKSPACE=/path/to/workspace` to use another location.
The expected layout is documented at the top of `config.py`. Before training the detector, set `path:`
in `configs/data_targeted.yaml` to the absolute location of the targeted dataset.

## Reproducing the results

**Without a GPU and without the images** — the statistics can be recomputed from the inference caches
shipped in `results/`:

```bash
mkdir -p workspace/video_temporal/experiments
cp results/in_domain/pipeline_raw_cache.json \
   results/cross_domain/crossdomain_raw_cache.json \
   results/cross_domain/crossdomain_ai_weapons_model_b_per_image.csv \
   workspace/video_temporal/experiments/
python scripts/eval/bootstrap_ci_config_a.py           # -> ci_metrics_config_a.json
python scripts/eval/definitive_pipeline_evaluation.py  # -> DEFINITIVE_PIPELINE_METRICS.json
python scripts/eval/evaluate_conservative_pipeline.py  # -> conservative_metrics.json
python scripts/eval/evaluate_conservative_crossdomain.py
python verification/reproduce_balanced_pool.py
python verification/crossdomain_image_counts.py
```

These six commands were run from a clean copy of this repository; the four JSON outputs are
identical to the files in `results/statistics/`.

**Full pipeline** (requires the datasets and checkpoints): run `scripts/data/` in the order
`split_videos → extract_frames → convert_annotations → extract_confusable_frames →
build_targeted_dataset`, then `scripts/train/train_baseline_targeted.py`, then the scripts in
`scripts/eval/`. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for all hyper-parameters, seeds and
known gaps.

### Reproducing statistical analyses

These scripts read the inference caches in `results/` and write to `results/statistics/`
(Fig. 5 and Fig. 6 to `figures/`); only Fig. 6 also needs the AI Weapons images (`JCS_AI_WEAPONS_ROOT`):

- Baseline threshold sweep: `python scripts/baseline_sweep.py`
- Video-level confidence intervals: `python scripts/video_level_ci.py`
- Clustered McNemar tests (Durkalski 2003): `python scripts/mcnemar_video_level.py`
- Fig. 5 Pareto tradeoff: `python scripts/make_fig5_pareto.py` (run after `baseline_sweep.py`)
- Fig. 6 cross-domain qualitative: `python scripts/make_fig6_qualitative.py`

### Training the ResNet18 verifier from scratch

The original training scripts are provided in `scripts/train/`:

- `train_rehead_ensemble.py` trains the three-seed ensemble (Models A, B, C with seeds 0, 42, 123)
  that produces the retained Model B checkpoint. In the original runs, on an RTX 3050 Ti Laptop GPU,
  one epoch took roughly one minute (estimated from file timestamps), i.e. a few minutes per model.
  ```bash
  python scripts/train/train_rehead_ensemble.py
  ```
- `train_rehead_classifier_v2.py` trains the single-seed v2 variant used as a reference in the
  Table 2 ablation.
  ```bash
  python scripts/train/train_rehead_classifier_v2.py
  ```

The other variants of the ablation are `train_rehead_classifier.py` (v1) and
`train_rehead_classifier_v{3,4,5}.py`; their validation histories and summaries are in
`results/classifier/`. All scripts read the balanced crop pool from
`data/classifier/metadata_balanced.csv` (checked by `verification/reproduce_balanced_pool.py`) and
load the crops from the workspace path given in each row (`cross_domain/datasets/rehead/{train,val}/`).
The crops themselves are generated by `scripts/data/generate_rehead_dataset.py`.

**Hyper-parameters** (identical for both scripts unless noted): ResNet18 initialised from ImageNet
weights, all layers fine-tuned, final layer replaced with Dropout(0.5) + Linear(512, 2). Weighted
cross-entropy loss with class weights [5.0, 1.0] (class 0 = `false_positive`, class 1 = `true_gun`).
AdamW optimizer with initial learning rate 1e-4, weight decay 1e-3, batch size 32. Cosine-annealing
learning-rate schedule over 25 epochs for `train_rehead_ensemble.py` (20 for v2), stepped once per
epoch. Early stopping on validation loss (patience 5); final checkpoint selected on the highest
validation macro-F1. Data augmentation: RandomHorizontalFlip (p = 0.5), ColorJitter (brightness 0.3,
contrast 0.3, saturation 0.2), RandomAffine (rotation ±10°, translation 10 %), RandomErasing
(p = 0.3), 224 × 224 resize, ImageNet normalisation.

## Known limitations of this release

- **Re-training is not bit-exact.** The classifier scripts fix the Python, NumPy and PyTorch seeds
  (seed 42 for Model B; no seed for v2) but do not enable cuDNN determinism, so re-training will not
  reproduce the released checkpoints bit-for-bit. The inference caches shipped in `results/` make every
  reported number exactly reproducible without re-training.
- **Images, frames and crops are not redistributed.** The source video shows identifiable actors;
  obtain the datasets from their original providers. The only exception is Fig. 6, which reproduces
  six AI Weapons images (CC BY 4.0, see Datasets).
- Comments and docstrings are in English; some printed messages and plot labels in the scripts are still in French.
- Figure 1 (method diagram) is included as an image only. Figures 2–4 are regenerated from the
  files in `results/` by `scripts/figures/render_fig{2,3,4}_*.py` (CPU only); Figure 5 by
  `scripts/make_fig5_pareto.py`; Figure 6 by `scripts/make_fig6_qualitative.py` (needs the AI Weapons images).

### Trained model weights
Trained model weights (YOLOv8s baseline detector and ResNet18 Model B classifier) 
are available from the corresponding author upon reasonable request.

## Datasets

### In-domain: Ruiz-Santaquiteria firearm video dataset
- Repository: https://data.mendeley.com/datasets/bbzpxhd22j/2
- DOI: 10.17632/bbzpxhd22j.2
- Reference: Ruiz-Santaquiteria, J., Muñoz, J.D., Maigler, F.J., Deniz, O. and Bueno, G. (2024).
  "Firearm-related action recognition and object detection dataset for video surveillance systems".
  Data in Brief, 52, 110030. DOI: 10.1016/j.dib.2024.110030
- License: CC BY-NC 3.0

### Cross-domain: AI Weapons dataset
- Source: Roboflow Universe, `platinum-pythons/ai-weapons`, version 40
- URL: https://universe.roboflow.com/platinum-pythons/ai-weapons
- Exported: 2023-09-01
- License: CC BY 4.0
- Fig. 6 reproduces 6 images from AI Weapons (platinum-pythons/ai-weapons v40, CC BY 4.0), compatible
  with this article's publication licence. Changes made for display: cropping, 3x3 median filtering,
  contrast equalisation of dark images and pixelation of one face; file names are listed in
  `results/statistics/fig6_qualitative_selection.json`.

## References

- Durkalski, V.L., Palesch, Y.Y., Lipsitz, S.R., Rust, P.F. (2003). "Analysis of clustered matched-pair
  data." Statistics in Medicine, 22(15): 2417-2428. DOI: 10.1002/sim.1438

## License

- **Code** (`*.py`, `configs/`): GNU Affero General Public License v3.0, see [LICENSE](LICENSE).
  The code depends on Ultralytics YOLOv8, which is AGPL-3.0.
- **Data, metadata, results, figures and model weights**: Creative Commons
  Attribution-NonCommercial-ShareAlike 4.0 International, see [LICENSE-DATA](LICENSE-DATA).
  These files derive from datasets with a non-commercial clause (CC BY-NC 3.0) and from
  CC BY 4.0 data; the original licenses and attributions still apply.

## Citation

Citation details will be added upon publication.
