# Audit 30 — Finalisation of the companion repository

- **Date:** 2026-12-22
- **Commit audited:** `36835b4` (parent `d0cbebc`)
- **Scope:** addition of the audit trail and of the script that produces the raw in-domain cache; pinning of matplotlib for byte-identical figures; contamination checks; public availability.

## 1. Changes in commit `36835b4`

| Path | Content |
|---|---|
| `AUDIT_TRAIL.md` | Summary of verdicts, chain of custody for Figure 5, reproduction commands, known limitations |
| `verification/audit_trail/README.md`, `26_`…`29_*.md` | Audits 26–29 |
| `scripts/pipeline/compare_thresholded_baseline.py` | Single inference pass that writes `pipeline_raw_cache.json`. Changes from the authors' original: repository path configuration (`config.py`) instead of absolute paths; English docstring, report strings and figure labels. No logic change. |
| `requirements.txt` | `matplotlib==3.11.2; python_version >= "3.11"` and `matplotlib==3.10.8; python_version < "3.11"` |

**Why `requirements.txt` uses environment markers.**
- matplotlib 3.11.2 declares `Requires-Python >= 3.11`, and no cp310 wheel is published.
- A bare pin would make the file uninstallable on Python 3.10, the version used for training and inference.
- PyPI was checked for every pinned package: wheels (platform-specific, abi3 or pure Python) exist for both cp310 and cp311.

## 2. Contamination checks (whole repository, before commit)

| Check | Result |
|---|---|
| Automated-tool or vendor terms (case-insensitive list) | 0 files |
| Absolute file-system paths (user home, root, mount, temporary or drive-letter prefixes) in .py/.md/.txt/.yaml/.json/.csv | 0 |
| French words in `scripts/`; accented characters in `scripts/` and the new files | 0 |
| Sensitive files (`*.key`, `*.pem`, `.env`, `*credentials*`) | 0 |
| E-mail addresses, phone numbers, user names in the new files | 0 |
| Secrets and access credentials | 0 |

## 3. Regeneration

| Test | Result |
|---|---|
| Fresh virtual environment (Python 3.11) installed from the committed `requirements.txt` lines (resolved to matplotlib 3.11.2, numpy 2.2.6); Figures 2–5 rendered | **MD5-identical** to `figures/`; Fig. 5 `d7ce1e67b5619d2b49a5e6c5bd9782d5` |
| Same with matplotlib 3.10.8 | MD5 differs for all four figures; canvas 1–15 px larger |
| Inference pass re-run with `scripts/pipeline/compare_thresholded_baseline.py` (different PyTorch/Ultralytics versions) | Cache content reproduced up to GPU floating-point non-determinism: 1,582/1,582 detections, no class or classifier-decision change; one detection at confidence 0.25001 → 0.24993 crosses the 0.25 threshold (see audit 28, section 6) |

## 4. Public availability

- `https://github.com/Ottoyounoussa/weapon-cascaded-detection` answers HTTP 200 without authentication (checked under the repository's previous name, `weapon-video-temporal`; see `AUDIT_TRAIL.md`).
- The `main` branch resolves to `36835b4`.
- The raw `figures/fig5_pareto_tradeoff.png` served at that commit has MD5 `d7ce1e67b5619d2b49a5e6c5bd9782d5`.

## 5. Verdict

**PASS**, with two documented caveats: environment markers instead of a bare pin (section 1), and the inference pass reproducible up to floating-point non-determinism (section 3).
