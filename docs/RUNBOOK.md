# RUNBOOK

How to run, watch, resume and verify the v2 pipeline. Every command below is
valid as written: flags were read from each script's argument parser.

## 1. Cold start

```
python --version                       # 3.13 (floor 3.12)
python -m pip install -r requirements.txt    # shared environment, no .venv
python scripts/check_all.py            # lint + types + 77 tests, the gate
python scripts/run_all_v2.py --dry-run       # print the stage plan
python scripts/run_all_v2.py                 # full run
```

One shared Python environment serves every project on this machine; never create
a per-project `.venv` (`environment.yml` is the conda equivalent, `isw-cme`).
`data/raw/` and `models/` are gitignored, so a fresh copy of the repository has
neither the raw corpus nor the trained models: restore them from your archive
before stage 12, which reads the OMNI/AIA corpus and the CDAW parquet.

### Optional: torch for the deep stage

Every stage except 32 runs without torch. `requirements.txt` does not pin it,
because the wheel is chosen by CUDA toolkit; the version used for the reported
results is torch 2.11.0+cu128:

```
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

Without torch the rest of the pipeline still runs: `src/vssc_sw/v2/deep.py`
imports torch lazily, stage 32 raises an `ImportError` that names the stage, and
the deep network test skips instead of failing.

### Hardware: the tree-training device (DEC-046)

`config/paths.yaml` carries `compute.tree_device`, shipped as `cpu`. Only
XGBoost and the deep stage can use a GPU: scikit-learn's forests, Ridge and SVR
have no GPU implementation, and the pinned LightGBM wheel has no CUDA learner.
The XGBoost GPU path was measured on the real Vsw +1 h task (61,358 x 64, 500
trees, idle machine) and rejected:

| device | first fit | warm fit | validation MAE |
|---|---|---|---|
| `cpu` | 7.10 s | **5.37 s** | 6.9840249672 |
| `cuda` | 5.09 s | **4.78 s** | 7.0431015833 (**+0.85 %**) |

About 1.1x on the 40 of stage 14's 120 fits that are XGBoost, for 0.85 % worse
validation and 0.64 % worse test MAE, so the reported numbers are the CPU ones.
Setting `tree_device: cuda` remains supported for experiments: the loader probes
CUDA with a real one-round fit and falls back to `cpu` with a message when the
device is unusable (CI, headless hosts). A GPU run changes every XGBoost number,
so it needs its own results directory and a decision row. Stage 14 records the
device that produced the fitted models in
`results/exp_03_trees/summary.json["compute"]`.

## 2. The full pipeline

```
python scripts/run_all_v2.py
```

Execution order, each stage a separate process with its log in `results/logs/`:
`12 13 14 15 16 17 18 18b 19 22 23 24 25 26 28 29 31 32 20 21 27 30`

Stages 22-29 and 31-32 run before 20-21 because figures and reports read them;
stage 27 re-renders the claim ledger and stage 30 attests everything, so both come
last. The run stops at the first failing stage and exits non-zero.

## 3. Resuming and partial runs

```
python scripts/run_all_v2.py --from 22          # resume here, in execution order
python scripts/run_all_v2.py --only 32          # one stage (label, not number)
python scripts/run_all_v2.py --only 18b 20 21   # several labels
python scripts/run_all_v2.py --from 22 --only 27 30
```

`--from` takes a stage number or label and follows the execution order above, so
`--from 20` runs 20, 21, 27 and 30; `--dry-run` prints the plan and runs nothing.
Any stage also runs directly, for example `python scripts/20_figures_v2.py`.

## 4. Re-running only figures, reports or verification

```
python scripts/run_all_v2.py --only 20 21   # regenerate figures, then reports
python scripts/run_all_v2.py --only 27 30   # ledger check + completion report
python scripts/27_verify_claims.py          # ledger check alone
python scripts/30_completion_report_v2.py   # completion report + test suite alone
```

Stage 21 rewrites `README.md`, `PROJECT_GUIDE.md`, `reports/RESEARCH_REPORT.md`,
`reports/PAPER_DRAFT.md`, `reports/TARGET_98_SCORECARD.md` and the generated
`docs/` files (including Part D of the claim ledger). Do not hand-edit those:
stage 21 overwrites them from the artefacts.

## 5. Where every artefact lives

| Stage | Writes |
|---|---|
| 12 | `results/exp_01_dataset/`, `data/processed/v2/`, `data/manifests/dataset_manifest_core.json`, `MODEL_INPUT_FEATURES.csv` |
| 13, 14 | `results/exp_02_baselines/`, `results/exp_03_trees/` (incl. `selected_models.csv`) |
| 15, 16 | `results/exp_04_cme_occurrence/`, `results/exp_05_cme_parameters/` |
| 17 | `results/exp_06_uncertainty/` |
| 18, 18b | `results/exp_07_aia_gate/` (18b: `seed_robustness*.csv`) |
| 19 | `results/exp_08_geomag_ablation/` |
| 20 | `results/figures/v2/` (20 figures: PNG + PDF + CSV), `results/exp_09_figures/figure_index.json` |
| 21 | `reports/`, `README.md`, `PROJECT_GUIDE.md`, `docs/CLAIM_LEDGER.md` Part D, generated `docs/` files |
| 22, 23 | `results/exp_10_cme_arrival/`, `results/exp_11_cme_aware/` |
| 24, 25 | `results/exp_12_seed_robustness/`, `results/exp_13_extreme_events/` |
| 26 | `data/manifests/model_manifest.json`, `data/manifests/model_manifest.csv` |
| 27 | `results/exp_14_claim_verification/claim_verification.json` |
| 28, 29 | `results/exp_15_feature_ablation/`, `results/exp_16_selection_sensitivity/` |
| 30 | `results/exp_17_completion/completion.json`, `results/exp_17_completion/pytest_output.txt`, `reports/PROJECT_COMPLETION_REPORT.md` |
| 31 | `results/exp_18_cdaw_donki/` |
| 32 | `results/exp_19_deep/` (`fits/`, `deep_summary.json`, `deep_results.csv`, `deep_comparisons.csv`), `models/v2/deep/`, `results/predictions/v2/deep/` |
| 33 | `results/exp_20_ceiling/` (`ceiling.csv`, `ceiling.json`, `saturation.csv`), `reports/ACCURACY_CEILING.md` |
| 34 | `results/exp_21_aia_image/` (`aia_image.csv`, `aia_image.json`), `reports/AIA_IMAGE_INPUT.md`; rebuilds `data/processed/aia_images_64.npz` from `data/raw/SDO_AIA_Daily_Dataset/raw/SWP_{193,211}` when it is absent (≈114 s, gitignored like the rest of `data/processed/`) |
| 35 | `results/exp_22_aia_cadence/` (`aia_cadence.csv`, `aia_cadence.json`), `reports/AIA_IMAGE_CADENCE.md`; rebuilds `data/processed/aia_images_6h_64.npz` from `raw/SWP_{193,211}_6h` when it is absent (≈12 min measured, 22,540 frames, 336 MB on disk, gitignored) |
| 36 | `results/exp_23_aia_window/` (`aia_window.csv`, `aia_window.json`), `reports/AIA_IMAGE_WINDOW.md`; reuses the stage-35 6-hourly cache and needs no rebuild of its own |
| 37 | `results/exp_24_aia_resolution/` (`aia_resolution.csv`, `aia_resolution.json`), `reports/AIA_IMAGE_RESOLUTION.md`; rebuilds `data/processed/aia_images_6h_128.npz` from `raw/SWP_{193,211}_6h` when it is absent (≈12 min measured, 22,540 frames at 128 px, ≈1.3 GB on disk, gitignored), reuses the stage-35 caches otherwise |
| 38 | `results/exp_25_aia_association/` (`aia_association.csv`, `aia_association.json`), `reports/AIA_IMAGE_ASSOCIATION.md`; reuses the stage-35 daily and 6-hourly 64 px caches and needs no rebuild of its own |
| 39 | `results/exp_26_aia_launch/` (`aia_launch.csv`, `aia_launch.json`), `reports/AIA_IMAGE_LAUNCH.md`; reuses the stage-35 daily and 6-hourly 64 px caches and needs no rebuild of its own |
| 40 | `results/exp_27_aia_content/` (`aia_content.csv`, `aia_content.json`), `reports/AIA_IMAGE_CONTENT.md`; reuses the stage-35 daily and 6-hourly 64 px caches and needs no rebuild of its own |
| 41 | `results/exp_28_aia_capacity/` (`aia_capacity.csv`, `aia_capacity.json`), `reports/AIA_IMAGE_CAPACITY.md`; reuses the stage-35 daily and 6-hourly 64 px caches and needs no rebuild of its own |
| 42 | `results/exp_29_aia_fov/` (`aia_fov.csv`, `aia_fov.json`), `reports/AIA_IMAGE_FOV.md`; derives `data/processed/aia_images_6h_crop64.npz` as a central spatial slice of the stage-37 `aia_images_6h_128.npz` when it is absent (seconds, no FITS re-read, gitignored like the rest of `data/processed/`), reuses the stage-35 caches otherwise |

Machine-readable metrics also land in `results/metrics/`, `results/tables/` and `results/predictions/`.

## 6. Logs

* `results/logs/stage<label>.log` - one log per stage, written by
  `run_all_v2.py`; it is rewritten on each attempt, so copy it before re-running
  if you need the previous failure.
* `results/exp_17_completion/pytest_output.txt` - raw test output from stage 30.
* Acquisition logs live with the data: `data/raw/SDO_AIA_Daily_Dataset/logs/`
  (`download_6h.log`, `download_6h_supervisor.log`) and `data/raw/donki/logs/download_donki.log`.

## 7. Recovering from a failed stage

1. `run_all` stops at the failing stage, prints
   `[run_all] FAILED at stage <label>; see <log>`, and returns a non-zero exit.
2. Read the tail of the log, e.g. `Get-Content results/logs/stage14.log -Tail 60`.
3. Fix the cause, then resume: `python scripts/run_all_v2.py --from 14`.
   Earlier stages' output stays intact: each stage is its own process and writes
   only its own directory.
4. Stage 27 reports `DRIFT`: the ledger no longer matches the artefacts.
   Re-render with `--only 21`, then re-check with `--only 27`.
5. Stage 30 reports `FAILED`: open `results/exp_17_completion/completion.json`,
   find the failing check id and fix it; a red test suite fails stage 30 by
   design. Re-run with `--only 30`.
6. A stage that died mid-write is safe to re-run: it rebuilds its own output.
   Never fix a stage by deleting data or models.

## 8. Quarantine convention

Invalid output is moved, never deleted, so the failure stays auditable. Worked
example - the stage-32 scaler bug (COR-08, 2026-11-30):

```
results/exp_19_deep/invalid_run_2026-11-30_scaler_bug/
    README.txt                      defect, effect, fix, which files it holds
    fits/ predictions/ weights/     the invalid run, kept whole
```

That run's 120 fits, 240 prediction tables and 120 weight files were moved here
instead of being removed; stage 32 re-ran from scratch and wrote the canonical
paths. For a future run: create `invalid_run_<YYYY-MM-DD>_<slug>/` beside the
live output inside the same `results/exp_XX/`, move the bad files in, write a
`README.txt` stating defect, effect, fix and that no claim consumed the numbers,
and record the move in `reports/project_audit/FILE_MOVEMENT_LOG.csv`.

## 9. Verifying integrity

```
python scripts/check_all.py               # lint + types + 77 tests
python -m coverage run -m pytest tests -q  # coverage: informational, not gated
python -m coverage report
python scripts/27_verify_claims.py         # ledger Part D vs artefacts; exit != 0 on drift
python scripts/30_completion_report_v2.py  # pytest + static gates, every attestation
python scripts/preflight_32.py            # dry pre-flight of stage 32's inputs
python scripts/compare_results.py         # does the tree reproduce HEAD numerically?
```

Stage 27 re-renders `docs/CLAIM_LEDGER.md` Part D and diffs it row by row
(`claim_verification.json` verdict `PASS`/`FAIL`); stage 30 recomputes every check
from files on disk and fails if a required check or the test suite fails; stage
12 hashes the dataset (`data/manifests/dataset_manifest_core.json`) and stage 26
hashes every trained model and prediction table
(`data/manifests/model_manifest.json`). Every figure is present as PNG + PDF +
CSV in `results/exp_09_figures/figure_index.json`.

### Reproducibility check (DEC-044)

`python scripts/compare_results.py` parses the tree and a git revision and prints
`REPRODUCES` when every scientific number is identical, or `DRIFT` with the
differing cells. Run-time fields (`train_seconds`, `generated_utc`, ...) are
printed as ignored, never counted. To check a stage from scratch:

```
git clone <repo> /tmp/check && cd /tmp/check
# link or restore data/ and models/ (they are gitignored)
python scripts/13_baselines_v2.py
python scripts/compare_results.py          # vs HEAD: must print REPRODUCES
```

That procedure is how COR-11 was found: stage 13 reproduced every metric exactly,
but its committed artefact had been written three commits earlier and still held
180 `NaN` skill values from a since-fixed `skill_score`.

**Ensemble stages are reproducible at the precision reported, not always bitwise
(DEC-045).** Measured on a stage-14 re-fit: LightGBM and XGBoost reproduced
bit-for-bit (80 of 80 records), while scikit-learn random forests differed by at
most 2.8e-13 relative (9.3e-16 absolute) in 38 of 40 records - thread scheduling
in float summation. No value changed at 4 significant digits and no task
selection flipped (smallest winner margin 1.6e-4). Use:

```
python scripts/compare_results.py --path results/exp_03_trees --tolerance 1e-12
```

The default stays exact so a genuinely small change is never excused; the
tolerance is the measured headroom for the stages whose libraries sum in
parallel (14, 22-26, 32).

### Interpreter floor (3.12)

`pyproject.toml` declares `requires-python >=3.12`, `ruff` targets `py312`, `mypy`
checks with `python_version = "3.12"`, and `.github/workflows/ci.yml` runs the same
three gates on 3.12 and 3.13. Both interpreters were executed on 2026-12-03:

| Interpreter | Where | Result |
|---|---|---|
| 3.13 | full tree (data and models present) | lint PASS, types PASS, **77 passed** |
| 3.12.10 | fresh clone (no data, no models) | lint PASS, types PASS, **45 passed, 32 skipped** |

Running the floor is what found COR-12: a deep-stage test called `torch` without
`pytest.importorskip`, so it failed with `ImportError` on any host without torch -
which is exactly what CI provisions, since torch is a stage-32 optional. Tests that
need an optional heavy dependency must skip, never fail.

Two caveats, stated so the check is not read as more than it is:

* The local 3.12 environment did **not** match the pins (numpy 2.2.6 and matplotlib
  3.10.3 rather than 2.5.2 and 3.11.0): this machine cannot reach `pypi.org`, and the
  mirrors that are reachable could not deliver the full set reliably. The local run
  therefore proves *interpreter* compatibility and stub-robustness (older numpy and
  matplotlib stubs are stricter about a float index and an unused ignore). That every
  pin has a cp312 wheel is a separate question, answered by CI: run `47070137422`
  installed `requirements.txt` and passed all four jobs on 3.12 and 3.13
  (`Install runtime + dev tools` succeeded on each).
* The clone has no corpus, so 32 tests skip. A 3.12 run *with* data is the same
  procedure as the full-tree row above, with the 3.12 interpreter.

## 10. Download supervisors (data acquisition)

6-hourly AIA corpus (DEC-037; resumable, manifest flushed about every 30 s):

```
python scripts/download_aia_6h.py --preflight           # probe availability, write nothing
python scripts/download_aia_6h.py --limit 20             # smoke run over 20 pending files
python scripts/download_aia_6h.py --end 2026-01-10       # full acquisition (resumes itself)
python scripts/resume_aia_6h.py                          # supervisor: probe, relaunch when bodies flow
python scripts/resume_aia_6h.py --probe-only             # one probe, print, exit
python scripts/download_status.py                        # one-shot progress snapshot
python scripts/download_status.py --watch                # live view, default refresh 5 s
python scripts/download_status.py --json                 # one JSON snapshot, then exit
```

Range, politeness and cadence: `--start`/`--end` (`YYYY-MM-DD`), `--workers`
(default 6), `--delay`, `--limit` (files), `--interval` (with `--watch`). The
status view is read-only and safe while the download runs; logs are in
`data/raw/SDO_AIA_Daily_Dataset/logs/`.

DONKI CME catalogue (needs `NASA_API_KEY` in the environment or the per-user
registry; see `SECURITY.md`):

```
python scripts/download_donki.py --dry-run
python scripts/download_donki.py --start 2010-01-01 --end 2026-01-10 --delay 0.6 --limit 5
```

Manifests: `data/raw/SDO_AIA_Daily_Dataset/download_manifest_6h.csv` and
`data/raw/donki/download_manifest_donki.csv`.

## 11. Troubleshooting

Symptom-driven help (missing modules, stage 21/27 failures, missing figures,
out-of-memory, Windows quoting): `docs/TROUBLESHOOTING.md`. Stage map and
"where the numbers live": `PROJECT_GUIDE.md`.
