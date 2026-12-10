# Phase 13 — Software Quality & Environment Report (2026-12-09)

## Gates (executed today)
- `ruff check .` — clean (archive/ and reports/project_audit/ excluded by config).
- `mypy src/vssc_sw` — clean (47 source files).
- Full pytest — **287 passed** before this phase's additions; +7 hardening tests
  added below (see Final Acceptance for the combined count).

## Static audit findings
| Check | Result |
|---|---|
| Syntax (AST parse, all src/scripts) | 0 errors |
| Hardcoded absolute paths in src/scripts | 0 (paths resolve via `vssc_sw.config.paths()`) |
| Circular imports | none observed — package imports cleanly (`deep`, `models`, probes importable) |
| Empty modules | `src/vssc_sw/utils/__init__.py` (empty package marker, harmless); 4 empty log files |
| Dead/legacy code | pre-v2 scripts 01–11 + `omniweb/` frozen & disclosed (DEC-003/011); `config/` (legacy) vs `configs/` (authoritative) dual dirs — documented, not moved |
| Error handling | stage scripts fail loudly (nonzero exit, traceback); per-figure/per-fit guards in orchestrators record FAILED/skipped rather than hiding errors |

## Dependency lockfile (deliverable)
`requirements.lock.txt` added: exact `pip freeze` of the project-relevant packages
in the running interpreter (CPython 3.13.14, shared user env):
numpy 2.5.2 · pandas 2.3.3 · scipy 1.18.0 · scikit-learn 1.9.0 · lightgbm 4.6.0 ·
xgboost 3.3.0 · matplotlib 3.11.0 · pyarrow 24.0.0 · torch 2.11.0+cu128 ·
astropy 8.0.2 · sunpy 8.0.1 · shap 0.52.0 · joblib 1.5.3 · PyYAML 6.0.3 ·
requests 2.34.2 · ruff 0.15.22 · mypy 2.3.0 · pytest 9.1.1 · coverage 7.15.2.
`aiapy` deliberately absent (not installed, not imported — gap G-02).
Note: `pyproject.toml` declares only floors and omits torch/astropy/sunpy/shap;
`requirements.txt` + this lockfile are the operative pins. **Not upgraded blindly** —
no package was changed by this phase.

## Environment test note (policy conflict, resolved)
The master prompt asks for a clean-venv test. The project’s standing Python policy
(`python-environment.md`) forbids per-project venvs and mandates the shared D:
environment. Resolution applied: **no new venv created**; environment quality is
evidenced instead by (a) the lockfile above, (b) the 2026-12-09 fresh-clone smoke
test (284 passed in a clean clone with data linked; 2 failures were junction-path
artifacts of that setup), and (c) the full gate in the shared interpreter.

## New hardening tests (`tests/test_v2_finalization_hardening.py`, 7 tests, all passing)
- Missing model file → `FileNotFoundError` (joblib) — loud failure, never silent.
- Corrupt FITS (garbage bytes) → astropy raises OSError/ValueError.
- Empty-input metrics → `{"n": 0}` explicit empty result.
- All-NaN and out-of-range (×10⁶) rows → committed pipeline still predicts finitely.
- Duplicate timestamps → deep windows spanning them are masked invalid.
- Missing feature column → `KeyError` (rate features).
- NaT timestamp in long-lag join → NaN lag, no crash; exact-hour values verified.

## Verdict
**PASS with warnings**: gates green and hardening tests added; warnings are the
pre-existing documentation-level items (dual config dirs, legacy frozen code,
pyproject/deep-dependency split across three env files — now superseded by the lockfile).
