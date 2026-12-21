# Ensemble vs v2 comparison

> Historical working note, written when the three-seed ensemble was evaluated. Its conclusion
> ("keep v2") predates the final choice: the published pipeline uses **Model B** (seed 42) as the
> verifier; see `REPRODUCIBILITY.md`. Script paths below are those of the original project; in this
> repository they are `scripts/train/train_rehead_ensemble.py` and `scripts/eval/evaluate_ensemble.py`.

## Configuration

3 ResNet18 models identical to v2 (dataset `datasets/rehead/metadata_balanced.csv`
unchanged, fixed `class_weights` [5.0, 1.0], identical regularisation/augmentation),
differing only by seed (0/42/123, which controls the initialisation of the head
weights and the batch shuffling order).
`scripts/train_rehead_ensemble.py` (training of the 3 models),
`scripts/evaluate_ensemble.py` (majority vote + weighted average).

## Identical val set (1005 true_gun + 201 FP)

| Configuration | Recall FP | Precision FP | Macro F1 | Δ recall vs v2 |
|---|---|---|---|---|
| v2 (reference) | 0.552 | 0.541 | 0.7275 | - |
| Model A alone (seed 0) | 0.522 | 0.568 | 0.7286 | -5.4% |
| Model B alone (seed 42) | **0.612** | 0.461 | 0.7057 | **+10.9%** |
| Model C alone (seed 123) | 0.517 | 0.528 | 0.7141 | -6.3% |
| Majority vote | 0.537 | 0.568 | **0.7329** | -2.7% |
| Weighted average | 0.527 | 0.570 | 0.7307 | -4.5% |

## Analysis

**Variance between individual models: real and not negligible.** FP recall
ranges from 0.517 (seed 123) to 0.612 (seed 42) with the seed alone, all
other settings being strictly identical: a standard deviation of 0.043
and a range of 0.095 (9.5 points) over only 3 draws. This confirms
that the performance of v2 (0.552) itself lies within this same seed-related
variance band, rather than being a "stable" value. This matters for the
interpretation of all earlier results (v2 to v5): part of the differences of a
few percentage points observed from one version to the next may simply reflect
this training variance rather than a real effect of the change tested.

**Gain from the ensemble: mixed, depending on the metric prioritised.**
Both aggregation strategies (majority vote, weighted average) slightly
improve macro F1 over v2 (+0.7% and +0.4%) and FP precision
(+5.1% and +5.3%), but **reduce FP recall** (-2.7% and
-4.5%), the metric treated as the priority in this project so far.
The mechanism is straightforward: Model B (seed 42), the only one to
exceed v2 on recall (+10.9%), is outvoted by A and C
(both more conservative) in the majority vote, and pulled
down in the average. The ensemble converges towards the median/consensus
behaviour of the 3 models, not towards that of the model most aggressive on
FP.

**Best voting strategy**: the majority vote achieves the best
macro F1 of the whole experiment (0.7329, above v2 as well), and an
FP precision slightly higher than the weighted average. If the selection
criterion were macro F1, the majority vote would be the best
configuration tested so far. On FP recall, however, neither ensemble
strategy exceeds v2, and Model B alone (without an ensemble)
remains the best single option on this specific metric, at the cost
of a clearly lower precision (0.461, the lowest of the whole
experiment).

## Verdict

### Ensemble equivalent to v2 → keep v2 (simpler)

Neither the majority vote nor the weighted average exceeds v2 on the
priority metric (FP recall); both are slightly lower
(-2.7% and -4.5%), within a gap comparable to the seed variance observed
between individual models (up to 10.9 points). The gain in macro F1 and
precision is real but marginal (<1% for macro F1). Given the
operational cost of maintaining and running 3 models as an ensemble
rather than a single one, with no net gain in FP recall, **v2 remains the
retained version** for the re-verification pipeline.

## Next step

Do not deploy the ensemble as it stands. Two possible directions, outside
the scope of this step:
1. The observed variance (0.517-0.612 depending on the seed) suggests that
   retraining v2 with a different seed could, by chance,
   reach an FP recall close to that of Model B (0.612), but this
   would be a non-reproducible, uncontrolled result rather than a
   methodical improvement.
2. An ensemble weighted towards the model most aggressive on recall
   (rather than an equal-share vote) could capture the benefit of
   Model B without diluting it. Not tested here; to be explored if this direction
   were pursued.

The full pipeline (Stage 4/5) continues to rely on **v2**, the only
version not modified by any of the v3/v4/v5/ensemble experiments.
