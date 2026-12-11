# Phase 7 — Final Software Verification (2026-12-11)

## Gates (executed post-cold-run)
| Gate | Command | Result |
|---|---|---|
| Lint | `ruff check .` (via check_all) | PASS |
| Types | `mypy src/vssc_sw` (49 files) | PASS |
| Tests | `pytest tests -q` | **317 passed**, 0 failed (39 warnings, deprecations only) |
| Completion | stage 30 | **22/22 PASS**, 5 documented gaps |

## Environment
- Interpreter: CPython 3.13.14 (shared user environment on D:, per project policy —
  no per-project venv created; see INITIAL_REPOSITORY_STATE.md conflict note).
- Lockfile: `requirements.lock.txt` (exact freeze of project-relevant packages:
  numpy 2.5.2, pandas 2.3.3, scipy 1.18.0, scikit-learn 1.9.0, lightgbm 4.6.0,
  xgboost 3.3.0, torch 2.11.0+cu128, astropy 8.0.2, sunpy 8.0.1, shap 0.52.0,
  ruff 0.15.22, mypy 2.3.0, pytest 9.1.1). `aiapy` absent by design (unused).
- Fresh-clone smoke (2026-12-09): 284 passed in a clean clone with data linked;
  remaining failures were junction-path artifacts + gitignored figure regeneration
  via stage 20 (by design). Main-repo suite is the authoritative gate.

## Model loading / prediction smoke (executed this finalization)
- Stage-14 joblibs (LightGBM/XGBoost/RF): load + predict finite on real rows; all-NaN
  row → finite (pipeline imputation); missing file → FileNotFoundError.
- Deep checkpoints (177 .pt): sampled loads across all 5 architectures on CPU+GPU;
  GPU inference bit-exact vs saved predictions (Phase 4).
- CPU fallback: every deep architecture runs on CPU through the same `predict` API
  (Δ ≤ 0.034 km/s float noise); tree models are CPU-native.

## Path configuration
- No hardcoded absolute paths in src/scripts (AST/grep audit: 0 hits); all roots via
  `vssc_sw.config.paths()`. Windows-compatible (pathlib throughout; one known
  Windows-only quirk — manifest os.replace collisions under concurrent readers —
  fixed with retry in DEC-092 follow-up).

## Verdict
**PASS.** No dependency was upgraded by this finalization; the lockfile records the
exact environment that produced every committed number.
