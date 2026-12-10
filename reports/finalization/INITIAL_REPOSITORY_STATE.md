# Initial Repository State — Master Execution (2026-12-09)

Read-only inspection before any modification. Historical claims from the 2026-12-09
audit were re-verified independently where cheap; anything not re-executed is marked
as historical.

## Repository identity

| Item | Value |
|---|---|
| Remote | `https://github.com/JDevender007/SW-CME.git` |
| Branch | `main` (synced with `origin/main`) |
| HEAD | `08bf920192f1ea50b7805461720acefb0f8adfe3` — "Figures 24-26 for the stage 49/50/51 probes (DEC-084)" |
| Working tree | **clean** (0 uncommitted files at inspection) |
| Recent commits | `1da7a00` stage-51 repro checkpoint · `28838e4` stage 51 · `28bf890` stage-50 checkpoint · `b71affe` stage 50 · `67f8d94` stage-49 checkpoint |
| Python | 3.13.14 (shared user environment on D:, per project python-environment policy) |
| GPU | NVIDIA GeForce RTX 3050 Laptop, 4096 MiB (nvidia-smi verified) |
| Torch | 2.11.0+cu128, CUDA available |

## Structure

```
src/vssc_sw/v2/      dataset, models, deep, eval, uncertainty, arrival, cme_tasks,
                     earth_directed, multimodal, coronagraph, aia, plots,
                     rate_features, capacity_probe, unreachable_probe, completion, ...
scripts/             stages 01..51 + run_all_v2.py orchestrator, check_all.py,
                     compare_results.py, download_* acquisition scripts
tests/               20 test files, 287 tests
configs/             splits.yaml (frozen split contract), + config/paths.yaml (legacy dir)
results/             exp_01..exp_38 experiment artefacts (947 JSON / 103 CSV tracked sets),
                     figures/v2 (26 figures, gitignored regenerables), logs/
data/                raw/ (OMNI, CME catalogues, AIA daily, coronagraph browse) + processed/
models/v2/           trees(120) deep(177) multimodal(80) rate(80) capacity(80)
                     linear(40) arrival(4) joblibs — gitignored, present on disk
docs/                DECISION_LOG (84), CLAIM_LEDGER (146 rows), TODO, HANDOVER, methodology...
reports/             RESEARCH_REPORT, PAPER_DRAFT, PROJECT_COMPLETION_REPORT, scorecards
archive/, omniweb/   frozen pre-v2 evidence/code (DEC-003/011) — never edited
```

## Completed stages (v2 chain, `scripts/run_all_v2.py` order)

12 dataset · 13 baselines · 14 trees · 15 occurrence · 16 CME parameters · 17 uncertainty ·
18/18b AIA gate · 19 geomagnetic ablation · 46 coronagraph features (runs before 22) ·
22 arrival · 23 CME-aware · 24 seed robustness · 25 extremes · 26 manifest ·
28 feature ablation · 29 selection sensitivity · 31 CDAW–DONKI cross-check ·
32 deep models · 33 accuracy ceiling · 34–43 AIA suite (committed-only, see below) ·
44 Earth-directed + supplement metrics · 45 CNN-LSTM · 47 thin multimodal ·
48 optional outputs · 49 rate features · 50 capacity probe ·
51 unreachable-cells attempt (validation-only) · 20 figures · 21 reports · 27 claim verification · 30 completion.

## Incomplete / unavailable components

| Component | Status |
|---|---|
| Stages 35–43 fresh reproduction | **NOT AVAILABLE** — 6-hourly AIA corpus + SWP channels removed (07.12 retention); committed results stand (DEC-071/N-20) |
| Coronagraph arrival arm | **NOT ESTIMABLE** — 0/89 primary test events covered in frozen split (DEC-072) |
| STEREO data | **NOT AVAILABLE** — never held; LASCO browse only |
| Full cold `run_all --from 12` | Not executed (19–22 h; per-stage reproduction verified instead) |
| `aiapy` | Not installed (not imported by any stage; raw-FITS reprocessing only) |

## Available datasets (verified present)

| Dataset | Location | Size/extent |
|---|---|---|
| OMNI hourly clean | `data/raw/SDO_AIA_Daily_Dataset/raw/Omniweb/processed/` | 140,496 rows, 2010→2026-01-10 |
| AIA daily cache | `data/processed/aia_images_64.npz` | 5,625 days × 2 ch × 64×64 |
| AIA raw daily FITS | `data/raw/SDO_AIA_Daily_Dataset/raw/` | present |
| CDAW catalogue | `data/raw/cme/cme_catalog.parquet` | 42,342 events |
| Matched events | `data/raw/cme/matched_events.parquet` | 623 rows (326 primary) |
| DONKI | `data/raw/cme/` (acquired) | 9,003 records (cross-check only) |
| Coronagraph browse | `data/raw/coronagraph/` | 3,759 files |
| Processed splits | `data/processed/v2/ds_core_{train,val,test}.parquet` | 61,368 / 26,280 / 52,848 rows |
| Total data store | — | ≈13.5 GiB |

Frozen manifests `download_manifest_daily.csv`, `download_manifest_6h.csv`,
`download_manifest_channels.csv` present and untouched.

## Model checkpoints (present, gitignored)

`models/v2/trees` 120 joblibs · `deep` 177 · `multimodal` 80 · `rate` 80 ·
`capacity` 80 · `linear` 40 · `arrival` 4. Total store ≈25.4 GiB. Sampled loads +
predictions verified in the 2026-12-09 audit (finite, correct dtypes).

## Existing test results (historical + re-verified today)

- Full suite re-run during the 2026-12-09 audit: **287 passed, 0 failed** (128.9 s), 32 warnings.
- `check_all.py`: ruff PASS, mypy PASS (46 files), pytest PASS.
- Completion gate: 22/22 PASS, 5 documented gaps (G-01…G-05).
- Claims: 134/134 generated rows matched, 0 drifted.
- Whole-tree compare: 635 tracked artefacts REPRODUCE at `--tolerance 1e-12`.
- Fresh-clone smoke (2026-12-09): 284 passed in a clean clone with data linked;
  remaining failures were junction-path artifacts of that setup.

## Dependencies

- `pyproject.toml`: floors only (numpy/pandas/scipy/sklearn/lightgbm/xgboost/matplotlib/
  pyarrow/yaml/requests) + dev extras. **torch/astropy/sunpy/shap are NOT declared there.**
- `requirements.txt`: pinned versions actually used + documented torch install line
  (cu128) and optional sunpy/astropy/aiapy notes.
- `environment.yml`: conda spec with near-pinned versions, shap included, sunpy/astropy commented.
- Installed today: torch 2.11.0+cu128 ✓, astropy ✓, sunpy ✓, shap ✓, aiapy ✗ (unused).
- No lockfile exists yet (Phase 10 deliverable).

## Known limitations (carried into finalization)

17/20 regression cells unreachable at R² 0.90 (stage 33); Bz skill ≈ 0 by +12 h;
conformal under-coverage on test; calibration regime-shift; CME occurrence at chance
from L1; CME parameters worse than climatology; image fusion negative (40/40);
arrival-speed physics invalid over 1 AU; disturbance conditioned on association;
tripled rounds hurt 40/40; tuned/ensemble/long-lag attempt flags 1/17.

## Potential implementation conflicts (flagged before changes)

1. **Clean-venv test (prompt §13) vs shared-environment policy** (`~/.config/opencode/python-environment.md` forbids per-project venvs). Resolution proposed: `pip freeze` lockfile in the shared env; no new venv.
2. **STEREO / five-branch attention multimodal** (prompt §5C/§10) vs frozen scope (DEC-073 thin multimodal only; no-download constraint). Resolution: data-availability assessment + documented stop unless supervisor approves acquisition/build.
3. **`config/` vs `configs/`** dual directories — `configs/splits.yaml` is authoritative; `config/paths.yaml` legacy. No move without approval.
4. **Downloads (AIA 6h, LASCO test frames, STEREO)** — gated by prompt §2.19: stop, estimate, request approval (Phase 5 deliverables will contain the estimates).
5. **No commit/push without approval** (prompt §2.17/§19) — finalization changes will be left uncommitted for supervisor review unless approval is given.
