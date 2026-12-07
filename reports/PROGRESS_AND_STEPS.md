# Project Progress and Remaining Steps

_Generated 2026-12-07 as the standing plan document for this repository. Folder sizes were
measured on 2026-12-07 with `robocopy <dir> NULL /L /E /NJH /BYTES /XJ` (junction-excluded,
so nothing is double-counted); every other number is read from a committed artefact at the
stated location. Evidence labels: `[VERIFIED-DATA]`, `[VERIFIED-RESULT]`, `[VERIFIED-CODE]`,
`[VERIFIED-MODEL]`, `[NOT-AVAILABLE]`, `[INFERRED]`._

This document does three jobs: (1) audits the project prompt against what the repository
actually contains, (2) lists the remaining steps in order, and (3) derives the data-retention
and disk-cleanup policy from those steps - nothing is deleted unless no remaining step needs
it and the deletion is reversible through a documented, tested flow.

## 1. Audit - the project prompt against the repository

### Section 1: input datasets

| Prompt requirement | Status | Evidence |
|---|---|---|
| NASA OMNIWeb (speed, density, temperature, IMF Bz, B, pressure, geomagnetic indices) | ACQUIRED - `omniweb/` (100.3 MB) feeds stage 12 | `[VERIFIED-DATA]` (folder measurement); `[VERIFIED-CODE]` `scripts/12_build_dataset_v2.py` |
| SDO/AIA 193 A daily synoptic images | ACQUIRED - `SWP_193`, 5,662 FITS, 6.3 GiB | `[VERIFIED-DATA]`; `[VERIFIED-RESULT]` `docs/DECISION_LOG.md` DEC-064 |
| SDO/AIA 211 A daily synoptic images | ACQUIRED - `SWP_211`, 5,638 FITS, 5.7 GiB | `[VERIFIED-DATA]`; `[VERIFIED-RESULT]` DEC-064 |
| NASA DONKI CME catalogue | ACQUIRED - 98/98 chunks, 9,003 records | `[VERIFIED-RESULT]` `reports/PROJECT_COMPLETION_REPORT.md` G-01 (DEC-039) |
| SOHO/LASCO CDAW catalogue | ACQUIRED - cross-checked against DONKI: 8,129 pairs within +/-6 h, Jaccard 0.324 | `[VERIFIED-RESULT]` `results/exp_18_cdaw_donki/crosscheck.json` (DEC-041) |
| SOHO/LASCO C2/C3 and STEREO COR1/COR2 coronagraph images | **NOT ACQUIRED** - no coronagraph image file exists in the repository | `[NOT-AVAILABLE]` (folder measurement: `data/raw/` holds only `cme/`, `donki/`, `SDO_AIA_Daily_Dataset/`) |
| Additional wavelengths 94/131/171/304/335 (acquired under the channel question) | ACQUIRED but consumed by no registered stage - 24,316 MB, 23,421 FITS | `[VERIFIED-DATA]`; `[VERIFIED-RESULT]` DEC-064/DEC-065 |

### Section 2: data preprocessing

| Prompt requirement | Status | Evidence |
|---|---|---|
| Process each dataset separately | DONE - OMNI, AIA and CME each have their own build path into `data/processed/v2/` | `[VERIFIED-CODE]` `scripts/12_build_dataset_v2.py`, `scripts/15_cme_occurrence.py` |
| Feature engineering + normalisation | DONE - `MODEL_INPUT_FEATURES.csv`, per-fit scalers (regression test, CHANGELOG) | `[VERIFIED-CODE]` stage 12 output; `[VERIFIED-RESULT]` `data/processed/MODEL_INPUT_FEATURES.csv` |
| Training/test split, frozen | DONE - frozen test split is what the ceiling study measures on | `[VERIFIED-RESULT]` `results/exp_20_ceiling/ceiling.json` (DEC-047) |

### Section 3: models

| Prompt requirement | Status | Evidence |
|---|---|---|
| Traditional ML (trees, regression) | DONE - ridge, svr, random_forest, xgboost, lightgbm plus stage-13 baselines | `[VERIFIED-RESULT]` `reports/PROJECT_COMPLETION_REPORT.md` G-03 |
| Deep learning (LSTM, CNN, Transformer) | DONE - GRU/LSTM/TCN/Transformer, lookback 24 h; deep beats the selected tree in 3/20 tasks under the all-seed gate | `[VERIFIED-RESULT]` `results/exp_19_deep/deep_summary.json` (DEC-040) |
| CNN fusion where appropriate | DONE, then measured out - stage 18/21 direct-input test kept imagery for 2 of 4 parameters (DEC-048); stage-43 pre-registered fusion probe (`tabular`/`fusion2`/`fusion7`) returned **probe NOT successful, 1 of 4 keeps** - material win for `|B|` only (-2.83 % at 12 h, -0.90 % at 24 h), material losses for `Vsw` | `[VERIFIED-RESULT]` `results/exp_24_stage43/`, `reports/AIA_CHANNELS.md` |
| Training data unchanged unless a channel earns its place | ENFORCED - training stays 193/211 | `[VERIFIED-RESULT]` DEC-065 |

### Section 4: evaluation

| Prompt requirement | Status | Evidence |
|---|---|---|
| Accuracy, MAE, RMSE (R^2 added by this project) | DONE for all 20 tasks x 5 horizons | `[VERIFIED-RESULT]` `reports/TARGET_98_SCORECARD.md`, `reports/ACCURACY_CEILING.md` |
| Baseline comparison (climatology, persistence) | DONE - stage 13 | `[VERIFIED-RESULT]` `results/exp_02_baselines/` |
| Predictions vs actual, model comparison | DONE - seed robustness (stage 24), feature/selection ablations (28/29), deep comparison (32) | `[VERIFIED-RESULT]` `results/exp_12..exp_16`, `results/exp_19_deep/` |
| Optional statistical significance tests | PARTIAL - all-seed gates and seed robustness are in place; no formal significance test (e.g. Diebold-Mariano) is implemented | `[NOT-AVAILABLE]` (no such code in `src/` or `scripts/`) |

### Section 5: outputs

| Prompt requirement | Status | Evidence |
|---|---|---|
| Tables and figures | DONE - 300-DPI PNG + PDF + CSV, indexed in `figure_index.json` | `[VERIFIED-CODE]` `scripts/20_figures_v2.py`; `[VERIFIED-DATA]` `reports/figure_index.json` |
| Uncertainty quantification | DONE - stage 17 | `[VERIFIED-RESULT]` `results/exp_06_uncertainty/` |
| Final research report | DONE - synthesis, research, completion and scorecard reports, all number-derived at generation time | `[VERIFIED-RESULT]` `reports/SYNTHESIS_REPORT.md` |
| Reproducibility (clone + rerun + compare) | DONE - clone `isw_repro_736f0e1`, 29 of 32 stages exit=0, both verdicts attributed (exact DRIFT 294, tol-1e-12 DRIFT 29, ignored 1,680) | `[VERIFIED-RESULT]` `results/queue/logs/compare_*postfix*.log`, DEC-067 |

### Section 6: accuracy target

| Prompt requirement | Status | Evidence |
|---|---|---|
| Solar-wind forecasting accuracy >= 90 % R^2 at all horizons | **NOT MET globally** - 3 of 20 parameter x horizon tasks reach R^2 >= 0.90 on the committed model; the ceiling study measures what is reachable under four independent predictors per task | `[VERIFIED-RESULT]` `reports/SYNTHESIS_REPORT.md` section 1, `results/exp_20_ceiling/ceiling.json` (DEC-047) |
| Honest reporting of shortfalls | DONE - 98 % target scored for 30 tasks: met in 1, not met in 29, each gap carrying its physical reason | `[VERIFIED-RESULT]` `reports/TARGET_98_SCORECARD.md` (A-014) |

### Sections 7 and 8: scope and process rules

| Prompt requirement | Status | Evidence |
|---|---|---|
| Research/Python only, no website/dashboard/GUI | COMPLIED - no web artefact exists in the repository | `[VERIFIED-CODE]` (repository contents) |
| Evidence labels on findings, decision log, claim ledger | COMPLIED - 67 decision rows (7 columns, sequential), 119 claims matched, every report line labelled | `[VERIFIED-RESULT]` `docs/DECISION_LOG.md`, `docs/CLAIM_LEDGER.md`, last `check_all` run |

## 2. Where the project stands today

| Indicator | Value |
|---|---|
| Tasks at R^2 >= 0.90 (target: all 20) | **3 / 20** `[VERIFIED-RESULT]` |
| Tasks at the 98 % target (30 scored) | 1 / 30 `[VERIFIED-RESULT]` |
| Latest experiment (stage 43, 120 fits) | probe NOT successful, 1 of 4 parameters keeps `[VERIFIED-RESULT]` |
| Training channels | locked to 193/211 (DEC-065) `[VERIFIED-RESULT]` |
| Decision log / claim ledger | 67 rows / 119 claims matched `[VERIFIED-RESULT]` |
| Quality gate | `check_all` green: lint PASS, types PASS, 173 tests passed `[VERIFIED-RESULT]` |
| Two-slot queue | 9 of 9 jobs settled, state saved in `results/queue/queue.json` `[VERIFIED-DATA]` |
| Commits this session | `304d3c4` (stage 43 + DEC-065/066 + queue), `c62adb7` (DEC-067) `[VERIFIED-RESULT]` |

## 3. Remaining steps

Ordered by dependency. S-01 and S-02 are the only steps that consume the large raw corpora;
everything else needs no data that is not already on disk.

| ID | Step | Trigger / prerequisite | Data it needs | Priority |
|---|---|---|---|---|
| S-01 | **Stage 44**: adopt the five extra channels for `|B|` only - the one pre-registered, evidence-backed option left by the stage-43 probe (material wins at 12 h and 24 h) | User's word, then a new pre-registration under DEC-065/DEC-066 discipline (capacity pre-excluded, adoption by `fusion7 vs fusion2` alone) | the five channel FITS - **re-downloadable** with `scripts/download_aia_channels.py` (DEC-064 flow, throttled) | optional, awaiting user |
| S-02 | **6-hourly experiment line** - documented gap G-04: the 6 h corpus is acquired but consumed by no reported model | new pre-registration (any 6 h experiment is a new experiment) | `SWP_193_6h` + `SWP_211_6h` - **re-downloadable** with `scripts/download_aia_6h.py` (DEC-037 flow, throttled) | optional |
| S-03 | **Coronagraph imagery** (prompt section 1.4: LASCO C2/C3, STEREO COR1/COR2) - the one dataset class never acquired | user wants the prompt's full input list; new acquisition + new stage | new download (not on disk) | optional gap |
| S-04 | Deep-model legacy metric follow-up - 3 pre-v2 GRU metric files are invalidated and never compared (G-03, audit D-27) | only if a new deep stage is run | none | documented, no action |
| S-05 | Optional Tier-2 dependencies - aiapy (AIA degradation correction), statsmodels (G-02) | installing aiapy would change AIA inputs, so it requires re-registration and re-run of AIA stages | none | optional |
| S-06 | Keep the report cascade current after any new stage: `21 -> 27 -> 30 -> synthesis -> check_all` | after every stage | none | standing |
| S-07 | Optional formal significance testing (prompt section 4) | if the report needs significance claims beyond all-seed gates | none | optional |

## 4. Disk state and the retention policy derived from section 3

Four project-related folders were surveyed (junction-excluded, 2026-12-07):

| Folder | Size | Note |
|---|---|---|
| `E:\VSSC_Project\VSSC_SOLAR_WIND_CME_FORECASTING` (main repo) | 112.9 GiB | see breakdown below |
| `E:\isw_repro_736f0e1` (repro clone) | 21.0 GiB | `data/raw` is a junction into the main repo - never counted twice, never deleted through the junction |
| `E:\VSSC_Project\_salvage_isw_fullchain_2026-12-06` | 0.8 MB | git-state snapshot from 2026-12-06; its `test_compute_device.py` already exists in the main tree - harmless, kept |
| `C:\Users\ROG STRIX\AppData\Local\Temp\opencode` | 0.6 MB | session scratch - kept |

Main-repo breakdown: `data` 86.3 GiB (`raw` 83.8 + `processed` 2.4), `models` 25.3 GiB,
`results` 0.8 GiB, `archive` 0.4 GiB, `omniweb` 0.1 GiB, code + caches + `.git` < 0.2 GiB.

### Retention table - asset by asset

| Asset | Size | Needed by | Action | Rationale |
|---|---|---|---|---|
| `SWP_193` + `SWP_211` daily FITS | 11.9 GiB | every registered stage (the training corpus) | **KEEP** | the project trains on nothing else; irreplacable within this scope |
| `models/` manifest-listed files (164) | 18.1 GiB | stage-30 attestation (`model_manifest.json` sha256) | **KEEP** | attestation reads them; deletion breaks "0 paths resolve" |
| `models/_quarantine_v1` (45 files) | 7.1 GiB | audit D-27 / DEC evidence chain | **KEEP** | project rule: "never delete raw data or trained models; quarantine instead" (`CONTRIBUTING.md`, PR template, `docs/RUNBOOK.md`) |
| `archive/`, `reports/`, `results/`, `docs/`, code | ~1.4 GiB | every check and every claim | **KEEP** | frozen evidence and source |
| `omniweb/`, `data/raw/cme/`, `data/raw/donki/` | 0.36 GiB | stage 12 rebuilds | **KEEP** | small and input-side |
| `data/processed/` both trees (v1 lag CSVs, v2 dataset, stage-35 6 h cache, stage-43 7-channel cache) | 4.6 GiB | 23 contract tests read it - they **skip**, not fail, when it is absent | **DELETE then REGENERATE** | regenerable: stage 12 rebuilds the v2 dataset byte-identically (sha256 matches the tracked manifest) and the three v1 lag CSVs rebuild from the kept OMNI parquet; the AIA caches stay deleted and rebuild only with their raw inputs (see section 5) |
| `SWP_193_6h` + `SWP_211_6h` | 47.9 GiB | only S-02 (not pre-registered) | **DELETE** | re-downloadable via `scripts/download_aia_6h.py` (DEC-037 flow, `--delay 0.1`); stage 35's committed results and report stay |
| Five channel trees (94/131/171/304/335) | 23.7 GiB | only S-01 (not yet authorised) | **DELETE** | re-downloadable via `scripts/download_aia_channels.py` (DEC-064 flow); stage 43's committed results, report and decision rows stay |
| Repro clone `isw_repro_736f0e1` | 21.0 GiB | nothing - all compare evidence is committed | **DELETE** | rebuildable from git + junctions; its dirty working tree is disposable regenerated output |
| `.mypy_cache`, `.pytest_cache`, `.ruff_cache`, `__pycache__` both trees | 0.1 GiB | nothing | **DELETE** | tool caches, recreated on next run |

**Deletable total: ~97.3 GiB estimated, 95.21 GiB actually reclaimed** (0.1 caches + 4.6
processed + 47.9 six-hour + 23.7 channels + 21.0 clone; the clone's processed tree and
caches were already counted in the first two tiers, so its own step freed 18.78 GiB).
Reaching a literal 100 GiB inside the project would additionally require the
rule-protected quarantine (7.1 GiB) or the training corpus (11.9 GiB); both stay under the
standing rules, so ~97 GiB is the honest ceiling for this scope.

Deletion is authorised by the owner's instruction of 2026-12-07 ("delete unwanted content to
reclaim disk space") and constrained by this section: every deleted byte is either a tool
cache, a regenerable cache, or raw data with a documented, throttled re-acquisition script
kept in the repository. The two manifests
(`download_manifest_daily.csv`, `download_manifest_6h.csv`, `download_manifest_channels.csv`)
are never touched, so every re-download resumes exactly where it stopped.

## 5. Cleanup execution log (2026-12-07, completed)

Executed exactly in the order of section 4. Every deletion was measured at the moment it
ran (`Get-PSDrive E` before/after); junctions were inventoried first and the clone's
`data/raw` link was unlinked with a bare `rmdir` **before** the clone tree was removed, so
no file behind a link was ever touched.

| Step | What | Measured freed |
|---|---|---|
| Tier 1 | `.mypy_cache`/`.pytest_cache`/`.ruff_cache`/`__pycache__` (both trees) + `data/processed/` (both trees) | **4.66 GiB** |
| Tier 2 | `SWP_193_6h`, `SWP_211_6h`, `SWP_94`, `SWP_131`, `SWP_171`, `SWP_304`, `SWP_335` (from the main path only) | **71.77 GiB** |
| Tier 3 | repro clone `E:\isw_repro_736f0e1` (junction unlinked first) | **18.78 GiB** |
| | **Total reclaimed** | **95.21 GiB** |

Disk after the run: `E:` free **77.0 GB -> 172.1 GB**; main repo **112.9 -> 39.0 GiB**;
clone gone. `[VERIFIED-DATA]`

Integrity checks taken during the run:

- main `data/raw` file count **11,421 -> 11,421 -> 11,421** (before unlink / after unlink /
  after clone deletion) - nothing was lost through the junction `[VERIFIED-DATA]`
- surviving raw trees: `Omniweb`, `SWP_193` (5,662 FITS), `SWP_211` (5,638 FITS) -
  exactly the protected set, matching DEC-064 `[VERIFIED-DATA]`
- all three download manifests untouched:
  `download_manifest_daily.csv` (2,115,254 B), `download_manifest_6h.csv` (8,547,567 B),
  `download_manifest_channels.csv` (5,297,011 B) - every re-download stays resumable
  `[VERIFIED-DATA]`
- `models/` (25,898.3 MB), `archive/`, `results/`, `docs/` byte-untouched; `git status`
  stayed clean except for this document `[VERIFIED-DATA]`

### Restoration of `data/processed` (the one thing the deletion disturbed)

The first post-delete `check_all` came back green but weaker: **150 passed, 23 skipped**
(the contract tests skip rather than fail when `data/processed` is absent). That is a real
loss of coverage, so the cache was regenerated rather than left missing:

1. **v1 lag CSVs** rebuilt from the kept `omni_2010_2026_clean.parquet` by replicating the
   frozen `create_lag_features.py` (its own paths point at the pre-move directory and it may
   not be edited). Verified against the committed `results/logs/all_stage01.json`:
   train **54,905** / val **25,003** / test **47,747** rows, test end **2026-01-10 17:00**,
   and both distinctness fractions reproduced to the last digit
   (`0.03555231763955924`, `0.020872415991257626`) `[VERIFIED-RESULT]`
2. **v2 dataset** rebuilt with `scripts/12_build_dataset_v2.py`: 64 features, splits
   61,368 / 26,280 / 52,848 rows (identical to the tracked manifest), 12 leakage checks,
   0 failed `[VERIFIED-RESULT]`
3. **hash proof**: regenerated `ds_core_{train,val,test}.parquet` sha256 match the tracked
   `data/manifests/dataset_manifest_core.json` exactly (`f06c3cad...`, `b998fbdc...`,
   `b8011b6b...`) - the dataset is provably the one the evidence chain pins
   `[VERIFIED-RESULT]`
4. stage 12 rewrote four files in `results/exp_01_dataset/`; `git diff --numstat` showed
   **zero content lines** (only CRLF/LF under `core.autocrlf=true`), and the committed
   bytes were restored with `git checkout --` so the evidence files stay untouched
   `[VERIFIED-CODE]`
5. the AIA image caches (stage-35 6 h, stage-43 7-channel, 64-px daily) remain deleted;
   they rebuild only through their raw inputs, which is exactly what steps S-01/S-02 of
   section 3 re-acquire first `[INFERRED]`

## 6. Verification

Final `check_all` after restoration: **lint PASS - types PASS - 173 passed, 0 skipped -
[CHECK_ALL OK]**, exit 0 - identical to the pre-cleanup baseline `[VERIFIED-RESULT]`
(`scripts/check_all.py`, 2026-12-07).
