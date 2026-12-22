# Audit 34 — Integrity of revised manuscript v7.4.1

- **Date:** 2026-12-22
- **Scope:** revised manuscript v7.4.1 (DOCX, 3,118,030 bytes), compared with v7.3.4 (audit 29). The check covers:
  - the embedded figures;
  - the corrections from audits 31 and 32 (bibliography, in-text citations, Table 6);
  - the corrections C1–C5 and P1–P3 from audit 27;
  - every new or changed paragraph.
- **Mode:** read-only. No file of the repository or of the experimental workspace was modified.

## 1. Method

```bash
# Embedded figures
unzip -o -q <manuscript-v7.4.1>.docx -d v741
md5sum v741/word/media/*

# Text: word/document.xml with paragraph and table-cell boundaries kept
python - <<'EOF'
import zipfile, re, html
x = zipfile.ZipFile("<manuscript-v7.4.1>.docx").read("word/document.xml").decode()
x = re.sub(r"</w:tc>", " | ", x); x = re.sub(r"</w:p>", "\n", x)
open("v741.txt", "w").write(html.unescape(re.sub(r"<[^>]+>", "", x)))
EOF
```

The extracted text was then checked in four ways:
- regular-expression searches for the old and new citation forms, the "~" estimates and the superseded values;
- a reference-by-reference comparison with the corrected list of audit 32;
- a check that every reference is cited in the text, and every in-text citation has a reference;
- a paragraph-level diff against v7.3.4.

## 2. Figures

All 9 files under `word/media/` are byte-identical to v7.3.4. The six scientific figures match `figures/`:

| Media file | MD5 | Repository figure |
|---|---|---|
| image4.png | 3160c7ab5c35a8cb44f705753f0bf359 | fig1 |
| image5.png | 8ed5d6c868f34551ab9738a3847ec9d2 | fig2 |
| image6.png | bbcca7b5a3ea4b551db7cf8bac1d098f | fig3 |
| image7.png | eb82b5f2b53fa94b9b37628492e1a054 | fig4 |
| image8.png | d7ce1e67b5619d2b49a5e6c5bd9782d5 | fig5_pareto_tradeoff.png |
| image9.png | b4fc6d8135e011eaf244c73dd531ed15 | fig6 |

`image1.png`–`image3.png` come from the journal template.

## 3. Bibliography (31 entries)

The bibliography holds the 26 entries of v7.3.4 plus 5 references added for Table 6.

| Audit 32 item | v7.4.1 | Result |
|---|---|---|
| Abdul Ameer, N.H., M. Al-Taee, A.S.T. Hussain, A. Hussian and H. Ali; ICMI 2025, pp. 1-6 | as specified | PASS |
| Bhardwaj, D., A. Ramamoorthy and P. Goyal (arXiv:2510.13326) | as specified | PASS |
| Soppari, K., M.A. Kalam, S. Garugu, D. Mannem, A. Pagidimari and P. Aluvala (Zenodo) | as specified | PASS |
| Liu et al. 2026a, IEEE TNNLS 37(2): 526-546 | as specified | PASS |
| Liu et al. 2026b, ACM TOMM 22(2): 1-20 | as specified | PASS |
| Ruiz-Santaquiteria, J., J.D. Muñoz, F.J. Maigler, O. Deniz and G. Bueno, 2024, Data in Brief 52: 110030 | as specified | PASS |
| 14 incomplete entries (volume, issue, pages, full venue name) | all completed | PASS |
| Added: Olmos 2018, Olmos 2019, Castillo 2019, Bhatti 2021, Ruiz-Santaquiteria 2021 | metadata identical to the Crossref records | PASS |

- Every reference is cited in the text, and every in-text citation has a reference.

## 4. In-text citations

| Form | Occurrences |
|---|---|
| "Ameer et al." without "Abdul" | 0 |
| "Kavitha and Poojitha" | 0 |
| "Bhardwaj and Poonam" | 0 |
| "Liu et al. (2025a/b)" | 0 |
| "Abdul Ameer et al." | 2 |
| "Soppari et al." | 2 |
| "Bhardwaj et al." | 2 |
| "Liu et al. (2026a)" | 2 |
| "Liu et al. (2026b)" | 2 |

## 5. Table 6 (comparison with prior work)

**"~" estimates:** none left (pattern `~\s?0\.\d`: 0 matches).

**Prior-work rows:** every value is identical to audit 31.
- Olmos et al. (2018): 84.21 % / 100.00 % / 91.43 %, 57 FP.
- Olmos et al. (2019): FP −49.47 %; precision +16 %; F1 +10.89 %.
- Castillo et al. (2019): 100 % / 88.62 % / 93.97 %. Knife detection, footnoted.
- Bhatti et al. (2021): 91 % / 91.73 %.
- Ruiz-Santaquiteria et al. (2021): test A 0.9188 / 0.8383 / 83.85; test B 0.9018 / 0.3367 / 34.68.
- Ruiz-Santaquiteria et al. (2024): no detection results.

**"This work" row:**
- FP-R on `confusion_sans_arme` of 2.12 % [0.85, 3.40]. The interval matches `ci_metrics_config_a.json` (0.00849 to 0.03397).
- mAP50 of 0.8376 [0.8214, 0.8582].
- Test set of 61 videos / 2,358 frames, as in the video-level split log.

## 6. Regression checks

| Check | Result |
|---|---|
| C1–C4: corrected confidence intervals present, superseded intervals absent | PASS |
| P1–P3: corrected prose present, superseded wording absent | PASS |
| 2.58 % and 0.849 | only in the sentence that motivates the 0.25 entry threshold (CONFIG-B) |
| 0.865, 6.20 %, 0.8718, 1,391, 54.0 % | absent |
| Fig. 5 caption | unchanged from v7.3.4 |

## 7. New or changed text

| Paragraph | Claim | Check |
|---|---|---|
| CONFIG-A-Conservative, operational choice | 0.4 percentage point higher mean FP-R | 1.91 − 1.51 = 0.40: PASS |
| | 75 % fewer wrongfully rejected true positives | (65 − 16) / 65 = 75.4 %: PASS |
| Positioning paragraph | descriptions of Olmos 2018, Castillo 2019, Bhatti 2021, Ruiz-Santaquiteria 2021 | consistent with audit 31: PASS |
| Non-comparability paragraph | differences in modality, data source, weapon type | PASS |
| ResNet18 rationale | 11.7 M parameters; about 1.8 GFLOPs per 224 × 224 crop | standard ResNet18 values; the crop size is stated in Methods: PASS |
| | about 6 % cascade overhead | `inference_timings.csv`: +5.99 % on GPU: PASS |
| | "verifier's F1 above the observed 0.612" | FAIL: 0.612 is the false-positive recall of Model B, not an F1 (macro F1 0.706) |
| | edge devices at 24-30 fps | not measured in this work; overhead measured on GPU |
| Repository-name paragraph | temporal fusion described as future work | no result claimed: PASS |

## 8. Follow-up

- **Fixed in v7.4.2:** the ResNet18 paragraph now reads "the verifier's false-positive recall above the observed 0.612 (macro F1 0.706)". It also states that the overhead was measured on an RTX 3050 Ti.
- **Still to do in v7.4.3:** the repository-name paragraph and the data-availability URL must be updated after the repository rename (see `AUDIT_TRAIL.md`).

## 9. Verdict

**PASS after correction.**
- The figures are byte-identical.
- The audit 31 and 32 corrections are complete.
- No numerical regression was found.
- The one wording error found in v7.4.1 is fixed in v7.4.2.
