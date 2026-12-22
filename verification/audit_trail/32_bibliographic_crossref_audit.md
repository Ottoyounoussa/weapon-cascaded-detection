# Audit 32 — Bibliographic verification against Crossref and DataCite

- **Date:** 2026-12-22
- **Scope:** 33 references:
  - the 26 entries of the bibliography of revised manuscript v7.3.4;
  - the 7 references added for the positioning table (audit 31).

## 1. Method

- Each DOI was resolved through `https://doi.org/{DOI}` with CSL-JSON content negotiation. This covers both Crossref (journal and conference DOIs) and DataCite (arXiv and Zenodo DOIs).
- Where details were missing, the Crossref API `https://api.crossref.org/works/{DOI}` was queried.
- The registered title, author list, year, venue, volume, issue and pages were compared with each manuscript entry.
- The two entries without a DOI were checked by URL.

## 2. Results

| Category | Count |
|---|---|
| DOI resolves to the cited title | 31 of 31 entries with a DOI |
| Entries with wrong authors, venue, title or year (corrected) | 6 entries in v7.3.4 |
| Entries correct but incomplete (volume, issue, pages or full venue name added) | 14 |
| Entries correct as they stand | 6 in v7.3.4; all 7 added references |
| Entries without DOI | 2: Ultralytics software (URL answers HTTP 200); AI Weapons dataset on Roboflow Universe (URL refuses automated requests, HTTP 403; not machine-verifiable) |

### Corrected entries

| v7.3.4 entry | Registered metadata | Correction |
|---|---|---|
| Ameer, N.H.A., M. Al-Taee, A.S.T. Hussain, 2025; venue "International Conference on Multidisciplinary Innovations" | DOI 10.1109/ICMI65310.2025.11141183. Family name "Abdul Ameer"; five authors (Abdul Ameer, Al-Taee, Hussain, Hussian, Ali); 2025 IEEE 4th International Conference on Computing and Machine Intelligence (ICMI), pp. 1–6 | Authors and venue corrected. In text: *Abdul Ameer et al. (2025)* |
| Bhardwaj, D. and G. Poonam, 2025 | DOI 10.48550/arXiv.2510.13326. Authors Bhardwaj, D.; Ramamoorthy, A.; Goyal, P. "Poonam" is a given name. | Authors corrected. In text: *Bhardwaj et al. (2025)*. A published version exists: PRICAI 2025, LNCS, pp. 167–183, DOI 10.1007/978-981-95-7084-3_11. |
| Kavitha, S. and A. Poojitha, 2025 | DOI 10.5281/zenodo.16930800. Six authors; first author Soppari, K. "Kavitha" and "Poojitha" are given names. | Authors corrected. In text: *Soppari et al. (2025)* |
| Liu, L., et al., 2025a | DOI 10.1109/TNNLS.2025.3610948. IEEE Transactions on Neural Networks and Learning Systems 37(2): 526–546, February 2026 | Year and volume. In text: *Liu et al. (2026a)* |
| Liu, J., et al., 2025b | DOI 10.1145/3785471. ACM Transactions on Multimedia Computing, Communications, and Applications 22(2): 1–20, online 10 February 2026 | Year and volume. In text: *Liu et al. (2026b)* |
| Ruiz-Santaquiteria, J., O. Deniz, M. Rodriguez and G. Bueno, 2024. "A video dataset for firearm detection in video surveillance scenarios" | DOI 10.1016/j.dib.2024.110030. "Firearm-related action recognition and object detection dataset for video surveillance systems", Ruiz-Santaquiteria, J., J.D. Muñoz, F.J. Maigler, O. Deniz and G. Bueno, Data in Brief 52: 110030 | **Title and authors corrected** (data source of this work) |

### Completed entries (details added from the registered metadata)

| Entry | Details added |
|---|---|
| Gowtham et al. 2025 | Full author list; 9(Special Issue): 192–200 |
| He et al. 2016 | pp. 770–778 |
| Kumar et al. 2025 | Full author list; full conference name; pp. 268–274 |
| Lin et al. 2014 | Computer Vision – ECCV 2014, LNCS; pp. 740–755 |
| Meng et al. 2024 | Full author list; full conference name; pp. 1854–1861 |
| Natha et al. 2025 | 13(2): 255–272 |
| Panjala et al. 2025 | Full conference name; pp. 1–6 |
| Sasikaladevi et al. 2025 | Co-authors; book title "Improving Threat Detection, Network Security, and Incident Response With AI", IGI Global; pp. 137–172 |
| Srinivasan and Chandariah 2025 | Full conference name; pp. 750–754 |
| Sulthana 2025 | 9(6): 1–9 |
| Thatikonda et al. 2024 | Full author list; pp. 359–363 |
| Wu et al. 2026 | 48(5): 5243–5260 |
| Zhang et al. 2025 | 34(3): 033012 |
| Zheng and Hsu 2025 | Full conference name; pp. 1–6 |

### References added for the positioning table

All seven match their registered metadata (title, authors, venue, volume, pages):
- Bhatti et al. (2021), 10.1109/ACCESS.2021.3059170;
- Castillo et al. (2019), 10.1016/j.neucom.2018.10.076;
- Olmos et al. (2018), 10.1016/j.neucom.2017.05.012;
- Olmos et al. (2019), 10.1016/j.inffus.2018.11.015;
- Ruiz-Santaquiteria et al. (2021), 10.1109/ACCESS.2021.3110335;
- Narejo et al. (2021), 10.1155/2021/9975700;
- Veranyurt and Sakar (2023), 10.1007/s11042-023-15358-1.

## 3. Verdict

**PASS after correction.**
- Every DOI resolves to the cited work.
- Six entries of v7.3.4 had wrong metadata, including the title and authors of the dataset article. Fourteen were incomplete.
- A corrected reference list was produced from the registered metadata, together with the in-text citation changes listed above.
- This audit verifies the reference metadata. Whether the corrections are applied must be checked in the final manuscript file.
