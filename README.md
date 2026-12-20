# Cascaded YOLOv8s + ResNet18 verification for false-alarm reduction on confusable objects in firearm detection

## Note on numerical values

All numerical values in this repository (confidence intervals, mAP scores, 
hyperparameters) correspond to the revised manuscript submitted to the Journal 
of Computer Science. Any earlier draft circulating with different values is superseded.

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

## Main results (test split, 2,358 frames; percentile bootstrap, 1,000 resamples, seed 42)

| Metric | Baseline YOLOv8s @ 0.25 | CONFIG-A |
|---|---|---|
| FPR `confusion_sans_arme` (confusable object, no firearm; n = 471) | 5.94 % [4.03, 8.07] | 2.12 % [0.85, 3.40] |
| FPR `confusion_pure` (firearm + confusable object; n = 579) | 1.55 % [0.69, 2.59] | 0.69 % [0.17, 1.38] |
| FPR `armes_propres` (firearm, no confusable object; n = 905) | 2.43 % [1.44, 3.43] | 1.99 % [1.10, 2.87] |
| FPR `background_pur` (neither; n = 403) | 3.97 % [2.23, 5.71] | 1.24 % [0.25, 2.23] |
| mAP50 | 0.8809 [0.8641, 0.8978] | 0.8376 [0.8214, 0.8582] |
| Precision / Recall | 0.9600 / 0.8772 | 0.9736 / 0.8394 |

Cross-domain (AI Weapons, 256 photographs of firearm replicas, every detection is a false alarm):
image-level false-alarm rate at confidence 0.25 goes from **14.45 % [10.16, 19.14]** to
**6.64 % [3.52, 9.77]** (37 → 17 images, −54.1 %).

Point estimates come from `results/statistics/DEFINITIVE_PIPELINE_METRICS.json` and
`definitive_comparison_q2_raw.json`; intervals from `results/statistics/ci_metrics_config_a.json`.
Category identifiers are kept as they appear in the code and data files.

## Repository layout

```
config.py              path configuration (all scripts read their roots from here)
configs/               YOLO dataset definition for the targeted subset
scripts/data/          video split, frame extraction, annotation conversion, targeted subset, hard negatives
scripts/train/         detector fine-tuning (Ultralytics)
scripts/eval/          stratified FPR, full pipeline, CONFIG-A/B/C, conservative variant, cross-domain, bootstrap, timing, error analysis
scripts/figures/       Pareto/trade-off figure, qualitative figure (selection + rendering)
verification/          independent checks (video-disjoint splits, balanced crop pool, cross-domain counts, classifier fit)
data/                  split definition, targeted-subset manifest, classifier crop metadata, AI Weapons manifest (relative paths)
results/               reference outputs: statistics, per-frame/per-image results, raw inference caches, detector training log, classifier summaries
docs/                  archived training report of the final classifier (Model B, ensemble comparison)
figures/               Fig. 1 pipeline diagram, Fig. 2 classifier ablation, Fig. 3 stratified FPR,
                       Fig. 4 cross-domain FPR, Fig. 5 Pareto trade-off, Fig. 6 qualitative examples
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
python verification/point6_ai_weapons_counts.py
```

These six commands were run from a clean copy of this repository; the four JSON outputs are
identical to the files in `results/statistics/`.

**Full pipeline** (requires the datasets and checkpoints): run `scripts/data/` in the order
`split_videos → extract_frames → convert_annotations → extract_confusable_frames →
build_targeted_dataset`, then `scripts/train/train_baseline_targeted.py`, then the scripts in
`scripts/eval/`. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for all hyper-parameters, seeds and
known gaps.

## Known limitations of this release

- **The training script of the ResNet18 verifier is not available** (it was lost). The recipe is
  documented in [REPRODUCIBILITY.md](REPRODUCIBILITY.md) with the confidence level of each
  hyper-parameter, and the exact training pool is in `data/classifier/metadata_balanced.csv`
  (reproduced by `verification/reproduce_balanced_pool.py`). The trained checkpoint is what makes the
  evaluation reproducible.
- **Images, frames and crops are not redistributed.** The source video shows identifiable actors;
  obtain the datasets from their original providers.
- Scripts and inline comments are partly in French.
- Figure 1 (method diagram) is included as an image only. Figures 2–5 are regenerated from the
  files in `results/` by `scripts/figures/render_fig{2,3,4,5}_*.py` (CPU only); Figure 6 by
  `scripts/figures/select_qualitative_examples.py` + `render_qualitative_figure.py` (needs the test images).

### Trained model weights
Trained model weights (YOLOv8s baseline detector and ResNet18 Model B classifier) 
are available from the corresponding author upon reasonable request.

## Datasets

### In-domain: Ruiz-Santaquiteria firearm video dataset
- Repository: https://data.mendeley.com/datasets/bbzpxhd22j/2
- DOI: 10.17632/bbzpxhd22j.2
- Reference: Ruiz-Santaquiteria, J. et al. (2024). "A video dataset for firearm detection".
  Data in Brief, 52, 110030. DOI: 10.1016/j.dib.2024.110030
- License: CC BY-NC 3.0

### Cross-domain: AI Weapons dataset
- Source: Roboflow Universe, `platinum-pythons/ai-weapons`, version 40
- URL: https://universe.roboflow.com/platinum-pythons/ai-weapons
- Exported: 2023-09-01
- License: CC BY 4.0

## License

- **Code** (`*.py`, `configs/`): GNU Affero General Public License v3.0, see [LICENSE](LICENSE).
  The code depends on Ultralytics YOLOv8, which is AGPL-3.0.
- **Data, metadata, results, figures and model weights**: Creative Commons
  Attribution-NonCommercial-ShareAlike 4.0 International, see [LICENSE-DATA](LICENSE-DATA).
  These files derive from datasets with a non-commercial clause (CC BY-NC 3.0) and from
  CC BY 4.0 data; the original licenses and attributions still apply.

## Citation

Citation details will be added upon publication.
