# Audit 29 — Integrity of the final revised manuscript (DOCX)

- **Date:** 2026-12-22
- **File audited:** `ARTICLE_JCS_v7_3_4.docx`, the final revised manuscript (3,114,664 bytes, MD5 `1a40a287250b09c84090bbb3ddc207d4`).
- **Reference:** the previous revision v7.3.2 and this repository.

## 1. Embedded figures

```bash
for n in $(unzip -Z1 ARTICLE_JCS_v7_3_4.docx 'word/media/*'); do
  echo "$(unzip -p ARTICLE_JCS_v7_3_4.docx "$n" | md5sum | cut -d' ' -f1)  $n"
done
```

| DOCX media | MD5 | Repository file | Result |
|---|---|---|---|
| `image4.png` | `3160c7ab5c35a8cb44f705753f0bf359` | `figures/fig1_pipeline_diagram.png` | identical |
| `image5.png` | `8ed5d6c868f34551ab9738a3847ec9d2` | `figures/fig2_classifier_ablation.png` | identical |
| `image6.png` | `bbcca7b5a3ea4b551db7cf8bac1d098f` | `figures/fig3_fpr_stratified.png` | identical |
| `image7.png` | `eb82b5f2b53fa94b9b37628492e1a054` | `figures/fig4_cross_domain.png` | identical |
| `image8.png` | `d7ce1e67b5619d2b49a5e6c5bd9782d5` | `figures/fig5_pareto_tradeoff.png` | identical |
| `image9.png` | `b4fc6d8135e011eaf244c73dd531ed15` | `figures/fig6_qualitative_examples.png` | identical |

- `image1`–`image3` are template graphics, identical to v7.3.2.
- The complete media set of the final manuscript is byte-identical to that of v7.3.2: no image was re-encoded when the document was saved.
- `image8.png` is the file regenerated from the raw cache in [28_pareto_forensic_audit.md](28_pareto_forensic_audit.md). **PASS.**

## 2. Corrections in the text

Text was extracted from `word/document.xml`, table cells included, and searched for the corrected and the superseded strings.

| Check | Expected (present) | Superseded (occurrences) | Result |
|---|---|---|---|
| C1 Table 3, pure background CI | [0.25, 2.23] | [0.25, 2.48]: 0 | PASS |
| C2 Table 4, @0.10 baseline CI | [18.36, 28.52] | [17.97, 28.13]: 0 | PASS |
| C3 Table 4, @0.10 pipeline CI | [6.25, 13.67] | [6.64, 13.67]: 0 | PASS |
| C4 Table 4, @0.05 baseline CI | [23.83, 34.77] | [24.22, 34.77]: 0 | PASS |
| C5 Fig. 5 caption | "Axes are (recall, mean FP-R)" with all six coordinates | — | PASS |
| P1a Conservative, target category | "from 2.12% to 2.97%" | 2.94 %: 0 | PASS |
| P1b Conservative, cross-domain | "from 6.64% to 7.03%" | 7.07 %: 0 | PASS |
| P2 v3 crops | "1,485 false-positive training crops" | "1,485 training crops": 0 | PASS |
| P3 | "baseline@0.50 at 2.97%" | "approximately 2.97": 0 | PASS |

**Text diff v7.3.2 → final.** Only these changes appear: one table note, four table cells, two paragraphs and the Figure 5 caption.

## 3. Scan for residual superseded values

| Pattern | Occurrences in final manuscript | Assessment |
|---|---|---|
| 2.58 % / 0.849 | 1 each, same sentence | Correctly attributed to the entry threshold 0.10 (CONFIG-B) as a Pareto-dominated point |
| CONFIG-A described as dominated | 0 | All four occurrences read "non-dominated" |
| 0.865 (rounding of baseline@0.50 recall) | 0 | 0.864 used throughout |
| 6.20 %, 0.8718, 1,391, 54.0 % | 0 | — |

## 4. Verdict

**PASS.**
- The figures in the final revised manuscript are byte-identical to the repository figures.
- All nine corrections (C1–C5, P1–P3) are present.
- No superseded value remains.

## 5. Verification command

```bash
unzip -p ARTICLE_JCS_v7_3_4.docx word/media/image8.png | md5sum
# expected: d7ce1e67b5619d2b49a5e6c5bd9782d5
```
