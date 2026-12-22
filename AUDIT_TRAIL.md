# Reproducibility certificate

This document records the chain of custody and the reproducibility of Figure 5 and of the numerical results of the companion manuscript. The manuscript is Journal of Computer Science submission 9936, "Cascaded YOLOv8s and ResNet18 with Hard Negative Mining for False Alarm Reduction on Confusable Objects in Firearm Detection".

## Chain of custody for Figure 5 (Pareto front)

```
Frozen detector and Model B checkpoints
  → results/in_domain/pipeline_raw_cache.json
       raw per-frame predictions on the 2,358 test frames
       (produced by scripts/pipeline/compare_thresholded_baseline.py;
        MD5 4ca00748272cd251a57e12b0ad4bada9)
  → results/statistics/{DEFINITIVE_PIPELINE_METRICS, definitive_comparison_q2_raw,
                        conservative_metrics, pareto_v2_raw}.json
       (produced by scripts/eval/definitive_pipeline_evaluation.py,
        scripts/eval/definitive_comparison_q2.py,
        scripts/eval/evaluate_conservative_pipeline.py,
        scripts/figures/render_pareto_v2.py)
  → figures/fig5_pareto_tradeoff.png
       (produced by scripts/figures/render_fig5_pareto_tradeoff.py;
        MD5 d7ce1e67b5619d2b49a5e6c5bd9782d5)
```

## Reproduction

```bash
pip install -r requirements.txt   # Python >= 3.11 for byte-identical figures (matplotlib 3.11.2)
python scripts/figures/render_fig5_pareto_tradeoff.py
md5sum figures/fig5_pareto_tradeoff.png
# expected: d7ce1e67b5619d2b49a5e6c5bd9782d5
```

Byte-identical figures were obtained with:
- matplotlib 3.11.2 (pip wheel);
- numpy 2.2.6;
- the serif font resolving to Liberation Serif.

With another matplotlib version or another font, the figures show the same plotted content but have a different MD5.

To check the Figure 5 embedded in the manuscript DOCX:

```bash
unzip -p <manuscript.docx> word/media/image8.png | md5sum
# expected: d7ce1e67b5619d2b49a5e6c5bd9782d5
```

If the media files are numbered differently, hash every file under `word/media/`: one of them must match.

## Scope

- **Bit-identical part.** Every step from the published raw cache to the result files and figures is deterministic and bit-identical.
- **Inference pass.** Running `scripts/pipeline/compare_thresholded_baseline.py` again needs two inputs that are not distributed here:
  - the frozen checkpoints;
  - the Ruiz-Santaquiteria test frames.

  In another software environment, the re-run reproduces the cache up to GPU floating-point non-determinism: all 1,582 detections are recovered, but one detection (confidence 0.25001 vs 0.24993) falls on the other side of the 0.25 threshold. The published cache is therefore the reference input for every reported number.
- **Paired tests.** The McNemar analyses were computed on the published caches. Their scripts are not included.
