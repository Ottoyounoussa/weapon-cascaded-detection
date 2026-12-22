# Audit 31 — Literature positioning: published numbers of prior work

- **Date:** 2026-12-22
- **Scope:** extraction of the published results of representative prior work in weapon detection, used to build the positioning table of the revised manuscript (Table 6). The table is meant to position the stratified false-positive metric, not to rank methods.

## 1. Method

- Each paper was identified by DOI.
- Full texts were obtained where openly available (author or publisher PDFs, arXiv HTML) and converted to plain text.
- Every number is quoted **verbatim** with its location (table or section). "Not reported" means absent from the text that was read; "not accessible" means the text could not be obtained.
- No value was estimated, rounded or taken from a secondary source.
- Bibliographic metadata were verified separately in [32_bibliographic_crossref_audit.md](32_bibliographic_crossref_audit.md).

## 2. Papers retained

| Reference | Source read | Test data | Model | Verbatim result (location) | Confusable objects |
|---|---|---|---|---|---|
| Olmos et al. (2018), Neurocomputing 275: 66–72 | Full text | 608 still images (304 with pistols) | Faster R-CNN, VGG-16 | "#TP 304, #FN 0, #TN 247, #FP 57, Prec. 84.21%, Rec. 100.00%, F1 91.43%" (Table 3) | Hands holding a cell phone or pen added to the negative class of an auxiliary database (Sec. 4.1.1); FP reported as counts |
| Olmos et al. (2019), Information Fusion 49: 271–280 | Full text | 9 self-recorded surveillance videos | Faster R-CNN, VGG-16 + binocular disparity fusion | "In average, the number of false positives is reduced by 49.47%"; precision +16%, F1 +10.89% (Sec. 5.3) | FP reported as counts per video (Table 2); no per-object breakdown |
| Castillo et al. (2019), Neurocomputing 330: 151–161 | Full text | 388 still images (Test-det) | R-FCN, ResNet101 | "#TP 335, #FP 0, Precision 100, Recall 88.62, F1 93.97" (Table 5) | Auxiliary classification classes for pen, mobile phone and cigarette (Sec. 4, Fig. 4); detection FP aggregated |
| Bhatti et al. (2021), IEEE Access 9: 34366–34382 | Abstract only | Not accessible | YOLOv4 (best of seven) | "F1-score of 91% along with a mean average precision of 91.73%" (abstract) | "relevant confusion objects inclusion concept is introduced to reduce false positives and false negatives" (abstract) |
| Ruiz-Santaquiteria et al. (2021), IEEE Access 9: 123815–123826 | Full text (arXiv:2010.13753v4) | Test A: 300 YouTube images; Test B: 300 Monash images | Darknet-53 hand-region classifier + pose (HRC+P) | A: "0.9188 \| 0.8383 \| 83.85"; B: "0.9018 \| 0.3367 \| 34.68" (precision, recall at score 0.5, AP; Tables 2 and 5) | Not stratified; "cell phones, keys or wallets may be an important source of false positives" left to future work (Sec. 6) |
| Ruiz-Santaquiteria et al. (2024), Data in Brief 52: 110030 (source of the data used in this work) | Full text | — | — | No detection results reported (data article). 398 videos: Handgun 141, Machine gun 139, No gun 118 (Table 4) | No-gun actions include holding a phone, a bottle or a can (Table 1); not evaluated per category |

**Caveat on Castillo et al. (2019).** This paper addresses cold steel (knife) detection, not firearms. It is included as a boundary case because its methodology is the closest to the present work: auxiliary classes for confusable hand-held objects.

**Values from this work** in the same table, from `results/statistics/ci_metrics_config_a.json` and `definitive_comparison_q2_raw.json`:
- FP-R on confusion_without_gun: 2.12% [0.85, 3.40];
- mAP50: 0.8376 [0.8214, 0.8582];
- test split: 61 videos, 2,358 frames (`verification/logs/verify_video_split.log`).

## 3. Papers not retained

| Reference | Reason |
|---|---|
| Narejo et al. (2021), Mathematical Problems in Engineering 2021: 9975700 | Publisher site blocks automated access. The abstract contains no numerical result. |
| Veranyurt and Sakar (2023), Multimedia Tools and Applications 82(28): 44259–44275 | Subscription access, no open copy; no abstract in Crossref/OpenAlex. Thermal imaging, a different modality. |

A paper attributed to "Veranyurt and Hussain (2024)" was searched for and **does not exist**: Crossref has no work co-authored by these two names.

## 4. Scientific caveat

Confusable hand-held objects are already addressed in the literature:
- as training negatives (Olmos et al., 2018; Bhatti et al., 2021);
- as auxiliary classes (Castillo et al., 2019);
- as an acknowledged false-positive source (Ruiz-Santaquiteria et al., 2021).

All retained studies report **aggregate** metrics. The contribution of the present work is therefore not the consideration of confusable objects as such. It is the **stratified evaluation**: false-positive rates reported per frame category (confusable objects without a gun, pure confusion, clean weapons, pure background), each with 95% bootstrap confidence intervals.

## 5. Verdict

**PASS.**
- Five studies and one data article provide verbatim, located values for the positioning table.
- Two candidate papers were excluded for documented reasons.
- No value in the table is estimated.
