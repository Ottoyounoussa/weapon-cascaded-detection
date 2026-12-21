# Re-verification classifier dataset (true_gun / false_positive)

> Working note written when the crop dataset was generated. Paths are those of the original
> project; in this repository the script is `scripts/data/generate_rehead_dataset.py` and the
> balanced manifest is `data/classifier/metadata_balanced.csv` (rebuilt exactly by
> `verification/reproduce_balanced_pool.py`).

## Context

Generated from the detections of the baseline `weapon-video-temporal/experiments/baseline_targeted_v1/weights/best.pt`
(fine-tuned YOLOv8s, test mAP50 = 0.9273) on the **train** (10009
frames) and **val** (2379 frames) splits of the targeted Ruiz-Santaquiteria dataset, at a low
confidence threshold (conf=0.10) to capture as many ambiguous cases as possible,
including the false positives identified in the stratified FP-R evaluation
(5.94% on `confusion_sans_arme`).

Script: `scripts/generate_rehead_dataset.py`
Output: `datasets/rehead/{train,val}/{true_gun,false_positive}/*.jpg` (not committed, gitignored)
Metadata: `datasets/rehead/metadata.csv` (raw), `datasets/rehead/metadata_balanced.csv` (balanced)

Labelling rule: for each YOLO detection, crop of the bbox with 20%
padding; label = `true_gun` if IoU with a GT bbox (all classes
combined) > 0.5, otherwise `false_positive`.

## Number of crops extracted

| Split | true_gun | false_positive | Total |
|---|---|---|---|
| Train | 6170 | 330 | 6500 |
| Val | 1263 | 201 | 1464 |
| **Total** | **7433** | **531** | **7964** |

## Distribution by source class (Handgun vs Machine_Gun)

| Split | Source class | true_gun | false_positive |
|---|---|---|---|
| Train | Handgun | 3227 | 92 |
| Train | Machine_Gun | 2943 | 238 |
| Val | Handgun | 648 | 85 |
| Val | Machine_Gun | 615 | 116 |

Observation: `Machine_Gun` generates proportionally more false positives
than `Handgun` (238 vs 92 in train, i.e. 72% of train FP on Machine_Gun),
consistent with the imbalance already observed in the stratified FP-R evaluation
(where most per-class FP were also on the Machine_Gun side).

## Distribution of source confidence

| Label | count | mean | std | min | 25% | median | 75% | max |
|---|---|---|---|---|---|---|---|---|
| false_positive (0) | 531 | 0.353 | 0.215 | 0.100 | 0.162 | 0.294 | 0.510 | 0.848 |
| true_gun (1) | 7433 | 0.807 | 0.122 | 0.100 | 0.804 | 0.838 | 0.861 | 0.938 |

False positives are clearly concentrated at lower confidence (median
0.294) than real firearms (median 0.838). This is encouraging for a
re-verification head: confidence alone already gives a partial separation,
but with a significant overlap (FP up to 0.848
confidence), so a simple stricter threshold is not enough to remove them
without sacrificing recall on real firearms of
comparable confidence.

## Crop size distribution (pixels, after 20% padding)

| | crop_w | crop_h |
|---|---|---|
| mean | 130.5 | 147.3 |
| std | 110.7 | 116.2 |
| min | 12.9 | 20.8 |
| 25% | 54.0 | 78.1 |
| median | 103.0 | 117.2 |
| 75% | 153.7 | 170.1 |
| max | 794.7 | 910.3 |

Large size heterogeneity (from very small crops of ~13-20 px to
large crops of >700-900 px), to be taken into account in the
classifier training pipeline (resize/normalisation required, and possibly an
augmentation strategy that preserves the legibility of small crops).

## Anomaly checks

No critical anomaly:
- 0 duplicated crop (unique `crop_path`)
- 0 null value in the metadata
- 0 degenerate crop (width or height < 10 px)
- 0 abnormally large crop (> 1000 px)
- Minimum observed confidence: 0.1001 (consistent with the conf=0.10 threshold)
- IoU labelling boundary strictly respected: max IoU of
  `false_positive` = 0.499, min IoU of `true_gun` = 0.501 (no leakage
  around the 0.5 threshold)

**Point of attention (not blocking)**: the raw train imbalance
(6170:330 ≈ **18.7:1**) is well beyond the target ratio of at most 1:5 to 1:10;
see the Balancing section. The total number of false positives (531) nevertheless
remains well above the minimum of 100 set for this dataset,
so there is no extreme-rarity problem.

## Balancing

| Split | Raw ratio (true_gun:FP) | Action | Ratio after balancing |
|---|---|---|---|
| Train | 18.7:1 (6170:330) | Subsampling true_gun → 1650 (seed=42) | **5.0:1** |
| Val | 6.3:1 (1263:201) | Subsampling true_gun → 1005 (seed=42) | **5.0:1** |

Approach adopted: **non-destructive**. All extracted crops (7964)
stay on disk; `metadata_balanced.csv` is a filtered manifest
(random subsampling of the majority class `true_gun` to a
5:1 ratio per split) to be used for classifier training. The
raw manifest (`metadata.csv`) remains available if a
`WeightedRandomSampler` approach is preferred at training time over
physical subsampling of the manifest.

| Split | true_gun (balanced) | false_positive | Balanced total |
|---|---|---|---|
| Train | 1650 | 330 | 1980 |
| Val | 1005 | 201 | 1206 |

## Next step

Stage 2 of Phase 4: training of the binary re-verification classifier
on `metadata_balanced.csv` (or `metadata.csv` + `WeightedRandomSampler`),
and evaluation of its ability to filter specifically the false positives of the
`confusion_sans_arme` category without reducing recall on true
detections.
