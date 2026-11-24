# PROJECT AUDIT — Integrated ML Framework for Solar Wind Forecasting and CME Arrival Prediction

**Audit date:** 2026-11-01
**Auditor:** automated read-only audit (no files modified or moved)
**Project root audited:** `E:\VSSC_Project\AIA 193 & 211\`
**Dataset root:** `E:\VSSC_Project\AIA 193 & 211\SDO_AIA_Daily_Dataset\` (36.9 GB, 33,913 files)
**Audit status:** COMPLETE — reorganization EXECUTED 2026-11-22 (see UPDATE block below).

---

> **UPDATE 2026-11-22 — reorganization executed (approved by user).**
>
> - **Top-level merge:** `E:\VSSC_Project` now contains a single folder, `AIA 193 & 211\`. `Sample\` and `VSSC_SpaceWeather\` were nested inside it via same-volume renames (185 + 625 files, content untouched, file counts verified before/after). `PROJECT_GUIDE.md` path references updated; no Python code hardcoded the moved roots; no scheduled tasks referenced them.
> - **CRIT-2 resolved (option A — verify-then-delete):** `SWP_split` (11,300 FITS, 12,824.5 MB) deleted after **full-tree SHA-256 verification: 11,300/11,300 files had byte-identical copies in `SWP_193`/`SWP_211`, 0 uncovered** (evidence: `DUPLICATE_MANIFEST_2026-11-22.txt`). Canonical `SWP_193`/`SWP_211` retained. The pre-existing `organized_*` copy was already absent at audit time.
> - **Additional byte-identical duplicates removed:** per-project `.venv` (565.2 MB — shared-env policy; global env verified with pytest 9.1.1 + full ML stack), 18 cache dirs (0.6 MB), 14 package model copies (2,575.1 MB — canonical `VSSC_SOLAR_WIND_CME_FORECASTING\models\` retained; 4 non-identical package models kept), `Sample\data\` (9 files, 256.3 MB — canonical `SDO_AIA_Daily_Dataset\raw\Omniweb\` retained), 3 package `lag_clean` parquets (18.2 MB). **Total reclaimed ≈ 16.24 GB.** 49 rows appended to `FILE_MOVEMENT_LOG.csv` (canonical log synced to the `AIA 193 & 211\reports\project_audit\` mirror — that mirror was later moved to `E:\VSSC_Project\archive\legacy_reports\project_audit\` in the final consolidation below; both copies remain hash-identical).
> - **Kept intentionally despite byte-identity:** package input lag CSVs + `omniweb.py` (self-contained package), dual audit-doc locations, per-project `cme_catalog`/`matched_events`, package `results\` (its own verification artifacts), legacy `models\*.save` and in-project duplicates (audit record).
> - **Post-reorg verification:** root pipeline `python omniweb.py --stage 03` → **121/121 passed**; standalone package `omniweb\` → **78/78 passed** (superset of the original 54/54 — stage-06 conformal artifacts now exist in the package).
> - **Final consolidation (2026-11-22):** after the root-file cleanup above, the folder `AIA 193 & 211\` was reduced to exactly what the main project needs per `config\paths.yaml`: **`VSSC_SOLAR_WIND_CME_FORECASTING\` (main project), `SDO_AIA_Daily_Dataset\` (`roots.dataset`, raw read-only), `data\` (`roots.legacy` + `omni_lag_dir` — the stage-01 `omni_*_lag.csv` inputs, 6 files, no other copy exists)**. The 5 items not referenced anywhere by the main project's config, code or docs were moved (same-volume rename, file counts verified) to **`E:\VSSC_Project\archive\`**: `Sample\` (185 files), `VSSC_SpaceWeather\` (625 files), legacy `models\` → `archive\legacy_models\` (14 files), legacy `results\` → `archive\legacy_results\` (107 files), legacy `reports\` → `archive\legacy_reports\` (6 files, **now includes this document's mirror**: `archive\legacy_reports\project_audit\`). Cited evidence (16 CRIT-1 metrics JSONs + 3 legacy report MDs) was copied verbatim into `legacy_root_files\` **before** the move. Verification after the move: root pipeline `omniweb.py --stage 03` **121/121 passed**, package `--stage 03` **78/78 passed**, SpaceWeather pytest **26/26 passed**. 7 further rows appended to `FILE_MOVEMENT_LOG.csv` (107 data rows total as of 2026-11-22 — 102 dated 2026-11-22 + 5 package-copy rows dated 2026-11-19; plus 3 `#` comment lines).
> - **Data-tree restructure + SpaceWeather removal (2026-11-22):** `AIA 193 & 211\` now holds exactly 2 entries — `VSSC_SOLAR_WIND_CME_FORECASTING\` and `data\` (`data\raw\SDO_AIA_Daily_Dataset\` — 11,312 files moved by same-volume rename with file count verified — plus `data\processed\` with the 6 stage-01 `omni_*_lag.csv` inputs). `config\paths.yaml` updated: `roots.dataset` → `../data/raw/SDO_AIA_Daily_Dataset`, and the **pre-existing stale** `aia_193`/`aia_211` references (`raw/organized_193|211`, absent since before the reorg — audit line 14 / S-2: MD5-identical to `SWP_*`) were corrected to `raw/SWP_193`/`raw/SWP_211` (the canonical copies), repairing 2 tests that were already failing beforehand; `docs\PROJECT_OVERVIEW.md` path updated to match. `archive\VSSC_SpaceWeather\` (625 files) **permanently deleted** per explicit user decision ("i dont need this VSSC_SpaceWeather"). Verified after: pytest **8/8**, `omniweb.py --stage 01` OK (chronological splits intact), `--stage 03` **121/121**, package `--stage 03` **78/78**. 2 rows appended to `FILE_MOVEMENT_LOG.csv` (109 data rows total as of 2026-11-22 — 104 dated 2026-11-22 + 5 package-copy rows; plus 3 `#` comment lines).
> - **Single-folder combine (2026-11-23):** `E:\VSSC_Project\` now contains **exactly one folder** — `VSSC_SOLAR_WIND_CME_FORECASTING\` — with everything inside it: the raw corpus at `data\raw\SDO_AIA_Daily_Dataset\` (11,312 files), the 6 stage-01 `omni_*_lag.csv` inputs at `data\processed\`, and prior-work evidence at `archive\` (`Sample` 185 + `legacy_models` 14 + `legacy_results` 107 + `legacy_reports` 6 files — the latter includes this document's mirror). The `AIA 193 & 211\` wrapper was removed after verifying zero files remained; every move was a same-volume rename with file counts verified. `config\paths.yaml`: `roots.dataset` → `data/raw/SDO_AIA_Daily_Dataset`, `roots.legacy` → `.` (all roots now resolve inside the project folder); `docs\PROJECT_OVERVIEW.md` updated (dataset path + reproduction `cd` command). Verified after: pytest **8/8**, `--stage 01` OK, `--stage 03` **121/121**, package `--stage 03` **78/78**. 10 rows appended to `FILE_MOVEMENT_LOG.csv` (**119 data rows** total: 114 dated 2026-11-22 + 5 dated 2026-11-19; plus 3 `#` comment lines).
> - `SWP_split` was referenced only by 3 legacy one-off scripts (`audit_omni.py`, `split_swp_data.py`, `verify_split.py`) — none in the active pipeline; the root cleanup above deleted `audit_omni.py`/`verify_split.py` and archived `split_swp_data.py`.
> - **Root cleanup (2026-11-22):** all 46 loose files at `AIA 193 & 211\` root were verified — **39 deleted** as not needed (`requirements.txt` and `project_structure.txt` were 0 bytes; the rest are superseded one-offs with no active references, repo-wide grep verified, findings preserved in this audit; superseded by `VSSC_SOLAR_WIND_CME_FORECASTING\scripts\01-09`) and **7 archived verbatim** as audit-record evidence to `VSSC_SOLAR_WIND_CME_FORECASTING\reports\project_audit\legacy_root_files\` (`train_models.py`, `train_omni.py`, `create_lag_features.py`, `split_swp_data.py`, `sdo_aia_daily_downloader.py`, `README.md`, `PROJECT_FULL_RESULTS.txt` — line-number citations resolve as e.g. `legacy_root_files\train_models.py:398-400`, line numbers unchanged). The root now contains only the 8 project folders. 46 further rows appended to `FILE_MOVEMENT_LOG.csv` (95 rows dated 2026-11-22 in total).

---

## 1. Executive Summary

This project is a **data-and-training-stage prototype**, not a finished framework. Verified state:

| Area | Status | Evidence |
|---|---|---|
| OMNIWeb data acquisition + cleaning | COMPLETE (with gaps) | 140,496 hourly rows 2010-01-01→2026-01-10, 24 params, 0 duplicate timestamps, NaN ≤6.2 %/col |
| SDO/AIA FITS download (193 Å + 211 Å) | COMPLETE (99.9 %) | 11,300 daily FITS files 2010-05-13→2025-12-31; manifest: 11,299 verified / 16 failed; 1 truncated `.part` |
| OMNI tabular forecasting models (Dataset A) | TRAINED BUT **INVALID FOR 3 h / 6 h** | `train_models.py:398-400` feeds `target_speed_1h` to every horizon; tree-model metrics identical across all horizons to ~15 significant digits |
| AIA-only forecasting (Dataset B) | **NOT TRAINED** | only a ~200-row pilot merge (`results/aia_omni_merged.csv`, 22 KB); figure code states "AIA features (not trained)" |
| Multimodal fusion (Dataset C) | **NOT TRAINED** | no multimodal model artifacts exist |
| CME arrival-time module | **NOT STARTED** | no CME catalog anywhere in the project |
| Propagation-delay alignment (solar→L1) | **NOT IMPLEMENTED** | AIA 00:00 UTC images merged to same-date OMNI rows; no delay model |
| Uncertainty quantification | HEURISTIC ONLY | RMSE/MAE ratio ≈1.67; no conformal/quantile intervals; identical across horizons (consequence of the target bug) |
| Documentation | PARTIAL + INACCURATE | README describes a 2-minute-cadence downloader that was not used; `PROJECT_FULL_RESULTS.txt` contains incorrect feature description and overstates multi-horizon validity |
| Tests / reproducibility harness | ABSENT | no pytest suite; no config file; absolute `E:\` paths hardcoded throughout; no project venv |

**Bottom line:** The data foundation (OMNI + AIA FITS) is real, verified, and usable. The only defensible trained result is **1-hour-ahead solar-wind-speed forecasting** (RF test MAE 3.98 km/s, R² 0.994 — plausible for persistence-dominated 1 h targets, though not yet independently recomputed). All 3 h/6 h tree-model results, the ensemble, uncertainty numbers, and the "95 % R² target achieved" claim inherit a target-assignment bug and must be **retrained and re-reported**. Datasets B, C and the entire CME module remain to be built per the master plan.

---

## 2. Project Directory Structure (as found)

```
E:\VSSC_Project\AIA 193 & 211\                  ← actual code/model root (NOT the dir named in the brief)
├── 42 Python scripts (flat, mixed purposes)
├── README.md, requirements.txt (downloader-only), PROJECT_FULL_RESULTS.txt
├── data/processed/            6 CSVs  (omni_{train,val,test}[_lag].csv, 124 MB)
├── models/                   14 files (305 MB: RF×3, XGB×3, LGBM×3, GRU×3, TCN×1, scaler)
├── results/                  107 files (84 figures PNG+PDF, 16 metrics JSON, 4 CSV/MD/JSON audit outputs)
├── reports/                    3 MD files (FIGURE_CATALOG, FIGURE_VALIDATION, OMNI_DATA_INVENTORY)
└── SDO_AIA_Daily_Dataset\     36.9 GB raw data
    ├── raw/
    │   ├── Omniweb/raw/         2 .lst (66.9 MB + 17.6 MB)
    │   ├── Omniweb/processed/   7 files (3 CSV + 4 parquet, incl. omni_ml_dataset.parquet)
    │   ├── organized_193/193/<Y>/<M>/<D>/   5,662 FITS (6.44 GB)
    │   ├── organized_211/211/<Y>/<M>/<D>/   5,638 FITS (5.79 GB) + 1 .part
    │   ├── SWP_193/193/...       5,662 FITS (6.44 GB)  ← MD5-identical copy of organized_193
    │   ├── SWP_211/211/...       5,638 FITS (5.79 GB)  ← MD5-identical copy of organized_211 (+ own .part)
    │   └── SWP_split/{train,test,val}/<ch>/<ch>/... 11,300 FITS (12.2 GB) ← copy2() of SWP_* (split_swp_data.py:84)
    ├── logs/download_daily.log
    └── download_manifest_daily.csv (11,315 rows)

E:\VSSC_Project\Sample\        separate prototype workspace: duplicate OMNI data + own scripts/plots/pytest cache
E:\VSSC_Project\VSSC_SpaceWeather\  prior completed project (reusable .venv with full ML stack)
```

**Structural finding S-1 (major):** The master brief names `SDO_AIA_Daily_Dataset` as the main directory, but all code, models, metrics, figures and reports live one level up in `AIA 193 & 211\`. Reorganization must reconcile this (proposal in §14).

**Structural finding S-2 (major, storage):** The same 11,300 daily images exist **three times** (organized_*, SWP_*, SWP_split = ~36.6 GB of the 36.9 GB total). Spot-verified: `AIA20200615_0000_0193.fits` MD5 `F0D7BF9BC97C…` identical in `organized_193` and `SWP_193`; `split_swp_data.py` provenance shows `shutil.copy2`. Roughly **24.5 GB are pure duplicates**. No deletion performed — see §14 options.

---

## 3. Data Inventory & Verification

### 3.1 OMNIWeb (source: NASA GSFC OMNIWeb, via `.lst` downloads)

| File | Rows × Cols | Range | Notes |
|---|---|---|---|
| `omni_2010_2026_clean.csv/.parquet` | 140,496 × 24 | 2010-01-01 → **2026-01-10** | primary ML source; 0 duplicate timestamps; NaN: alpha 6.15 %, plasma_beta 1.1 %, others ≤1.0 % |
| `omni_1965_2026_clean.csv/.parquet` | 534,960 × 24 | 1965-01-01 → 2026-01-10 | high NaN pre-1990s (20–40 %/param) |
| `omni_combined_clean.csv/.parquet` | 534,960 × 24 | same | **byte-size identical to 1965 file — redundant copy** |
| `omni_ml_dataset.parquet` | 343,897 × 17 | 1965-07-29 → 2026-01-10 | earlier-iteration ML table with precomputed `*_t+1h/3h/6h` targets + hour_sin/cos; derived from 1965 base |

24 parameters verified by header inspection: `timestamp_utc, year, day_of_year, hour_utc, b_field_mag_avg_nt, bx_gse_nt, by_gse_nt, bz_gsm_nt, sigma_b_mag_nt, sigma_bx_nt, sigma_by_nt, sigma_bz_nt, proton_temperature_k, proton_density_cm3, flow_speed_kms, alpha_to_proton_ratio, flow_pressure_npa, electric_field_y_mvm, plasma_beta, kp_times_10, dst_index_nt, ap_index_nt, ae_index_nt, kp_index`.

**Data finding D-1:** The brief's "2010–2026" OMNI range actually ends **2026-01-10** (10 days of 2026). AIA coverage ends 2025-12-31; usable AIA↔OMNI overlap = 2010-05-13 → 2025-12-31.

### 3.2 SDO/AIA daily FITS (source: JSOC synoptic, `jsoc1.stanford.edu/data/aia/synoptic/`, 00:00 UTC daily)

| Channel | Files on disk | Manifest verified | Missing calendar days | Notes |
|---|---|---|---|---|
| 193 Å | 5,662 | 5,662 (+7 failed rows) | 50 of 5,712 | 2010-05-13 → 2025-12-31 |
| 211 Å | 5,638 (+1 `.part`) | 5,638 (+8 failed rows) | 74 of 5,712 | same range; `.part` = 2022-04-30, 811,008 bytes (truncated) |

Validation via `astropy` (system Python 3.13.14, astropy 8.0.2) on 3 samples across 2011/2020:
- Structure: Primary HDU `NAXIS=0` (header only) + **`CompImageHDU` ext 1, 1024×1024** (compressed JSOC synoptic product; naive `hdul[0].data` returns `None` — readers must use ext 1 and `memmap=False`).
- Headers: `DATE-OBS` matches filename date; `WAVELNTH` 193/211 correct; `QUALITY=0`; `LVL_NUM=1.5`; `CDELT1=2.4`″; `EXPTIME` ~2–3 s.
- Pixels: ~99.5 % nonzero, sane DN ranges (e.g. 193 Å 2020-06-15: min −1.69, max 4776, mean 103).
- Manifest (11,315 rows): status `verified` 11,299 / `failed` 16; download log shows transient JSOC timeouts + one DNS outage on 2026-10-23.

**Data finding D-2 (minor):** 1 failed/incomplete file (`AIA20220430_0000_0211.fits.part`) and ~50/74 missing days per channel are recoverable by re-running the downloader.

### 3.3 Derived splits

- **Tabular** (`create_lag_features.py`): train 2010-2016 (54,905 lag rows), val 2017-2019, test 2020-2026; chronological, targets `target_speed_{1,3,6}h` via `shift(-h)` with aligned dropna. Non-lag variants (`omni_{train,val,test}.csv`, 60,299/26,101/51,163) used only for EDA/figures.
- **Image** (`SWP_split/`): train 2010-2016 (4,776), test 2017-2019 (2,173), val 2020-2025 (4,351); zero filename overlap between splits (leakage check passed). **Naming is inverted vs the tabular convention** (tabular val=2017-19/test=2020+; image test=2017-19/val=2020-25) — see issue MAJ-5.
- **Data quality quirk D-3 (minor):** `omni_*_lag.csv` header contains **`proton_temperature_k` twice** (59 columns total); pandas would silently rename the second to `proton_temperature_k.1`.

---

## 4. Code Inventory (42 scripts, flat layout)

| Category | Scripts | Assessment |
|---|---|---|
| Downloaders | `sdo_aia_downloader.py` (2-min cadence, unused for bulk data), `sdo_aia_daily_downloader.py` (used; produced manifest + log) | functional; absolute paths; README documents the wrong one |
| OMNI pipeline | `inspect_omni*.py`, `audit_omni.py`, `clean_data.py`, `create_lag_features.py`, `train_omni.py` (earlier iteration), `eda_solar_wind.py` | lag pipeline sound; two generations coexist |
| AIA pipeline | `organize_fits*.py`, `check_*.py`, `inspect_fits.py`, `extract_aia_features.py`, `aia_omni_features.py`, `pilot_aia.py`, `pilot_years.py`, `convert_fits_to_npz.py`, `split_swp_data.py`, `verify_split.py` | pilot-scale only; NPZ conversion output not found |
| Training | `train_models.py` (560 lines; RF/XGB/LGBM/GRU/TCN), `ensemble.py` | **contains the critical target bug (§7, CRIT-1)** |
| Figures | `gen_omni_figs.py`, `gen_aia_figs.py`, `gen_model_figs.py`, `gen_ensemble_figs.py`, `gen_methodology_figs.py`, `gen_rf_diagnostics.py`, `visualize_models.py`, `parse_models.py` | many figures generated from reported metrics rather than predictions (feature-importance panels explicitly disabled due to a 27-vs-50 feature mismatch note) |
| Misc | `debug_paths.py`, `requirements.txt` (requests/urllib3/astropy only) | no project venv; ML dependencies undocumented |

No notebooks. No tests. No config module — paths hardcoded to `E:\VSSC_Project\AIA 193 & 211` in at least `split_swp_data.py`, `train_models.py`, `inspect_omni_csv.py`.

---

## 5. Completed Modules (verified)

1. **OMNIWeb acquisition & cleaning — COMPLETE.** Counts, ranges, NaN rates and duplicate-timestamp check independently recomputed (§3.1). Matches the brief's claimed 140,496 × 24.
2. **SDO/AIA daily FITS corpus — COMPLETE (99.9 %).** 11,300 valid compressed FITS; manifest + log traceable to JSOC URLs; FITS content spot-validated with astropy (§3.2).
3. **Chronological tabular splits with lag/rolling/time features — COMPLETE.** 55 feature columns (17 raw params + 15 lags + 16 rolling stats + 7 time features); scaler fit on train only (`omni_scaler.save`); no shuffle observed.
4. **Image split materialization (`SWP_split`) — COMPLETE but unused.** Verified chronological, leakage-free; no model has consumed it.
5. **EDA & data-audit artifacts — COMPLETE.** `data_quality_report.md`, `dataset_summary.json`, `file_inventory.csv`, `aia_image_inventory.csv`, 42 PNG + 42 PDF figures, `figure_metric_source.csv` (62 rows), 3 report MDs.
6. **1 h-ahead OMNI models — TRAINED (provisional acceptance).** RF test MAE 3.979 / R² 0.9941; XGB 4.733 / 0.9930; LGBM 4.837 / 0.9928; persistence baseline claimed 8.67 km/s (figure exists; no machine-readable persistence JSON found). GRU 1 h (48.7) and TCN (99.3, bias ≈ −99 → broken scaling) fail to beat persistence.

---

## 6. Incomplete / Missing Modules (per master plan)

| # | Module | Status | Evidence |
|---|---|---|---|
| 1 | Horizon-correct 3 h / 6 h OMNI models | **INVALID — retrain required** | CRIT-1 (§7) |
| 2 | Dataset B: AIA-only forecasting | not started (pilot merge only, ~200 rows) | `results/aia_omni_merged.csv` 22 KB; `gen_aia_figs.py:175-180` |
| 3 | Dataset C: multimodal OMNI+AIA | not started | no artifacts |
| 4 | Solar→L1 propagation-delay alignment | not implemented | same-date merging only |
| 5 | CME arrival-time prediction | not started | **no CME catalog in project** |
| 6 | Proper uncertainty quantification | heuristic only | `uncertainty_estimates.json` = RMSE/MAE ratio; identical across horizons |
| 7 | SHAP / rigorous explainability | not implemented | only built-in RF importances (disabled in figures) |
| 8 | Extreme-event / quiet-vs-disturbed evaluation | figure only, no metrics JSON | `results/ensemble/quiet_disturbed.*` |
| 9 | Tests, config, reproducibility harness | absent | no pytest; no seed logs; hardcoded paths |
| 10 | Documentation set (10 docs per brief) | partial + inaccurate | README wrong scope; methodology/architecture/finding docs missing |

---

## 7. Critical Issues (must fix before any results are reported)

**CRIT-1 (critical) — All "3 h / 6 h" tree-model results are 1 h results.**
`train_models.py:398-400`:
```python
y_train = df_train['target_speed_1h'].values  # All horizons share same row count
y_val   = df_val['target_speed_1h'].values
y_test  = df_test['target_speed_1h'].values
```
The same `y` (1 h target) is passed into `train_ml_models(...)` and `train_deep_models(...)`, which then loop over `HOURS=[1,3,6]` and save `{model}_{h}h` files. Consequences, all independently confirmed:
- RF/XGB/LGBM metrics for 1 h/3 h/6 h are **identical to ~15 significant digits** (e.g. RF test MAE 3.9786031661151235 / 3.978603166115123 / 3.978603166115123).
- `ensemble_results.json` and `uncertainty_estimates.json` repeat the same numbers for all horizons.
- `PROJECT_FULL_RESULTS.txt` rationalizes this as "multi-horizon consistency is dataset property" and "RF outputs [3.979, 3.979, 3.979]" — it is a bug, not a property. (GRU metrics differ across horizons only because its lookback window varies, not because the target varies.)
- **Affected claims:** every 3 h/6 h number, the ensemble, the uncertainty ranges, and "95 % R² target achieved" as a *multi-horizon* result.
- **Fix:** per-horizon `y = df[f'target_speed_{h}h']`, retrain RF/XGB/LGBM (CPU-cheap), optionally GRU/TCN on GPU, regenerate metrics/figures, supersede `PROJECT_FULL_RESULTS.txt`.

**CRIT-2 (major) — ~24.5 GB triple-stored FITS.** organized_* + SWP_* + SWP_split are byte-identical copies (spot-hash + code provenance). No deletion until explicit approval + full-hash verification (§14). **RESOLVED 2026-11-22:** `SWP_split` (12.8 GB) deleted after full-tree SHA-256 verification (11,300/11,300 covered, 0 uncovered); `SWP_193`/`SWP_211` retained — see UPDATE block at top.

**MAJ-1 — Conflicting ensemble artifacts.** `ensemble_horizon.json` contains `NaN`/`Infinity` and RF weight 0.0; `ensemble_results.json` contains sane weights (0.5433/0.4567). Which is authoritative is undocumented; the figure pipeline used the latter.

**MAJ-2 — Documentation inaccuracies.** README describes a 2-min-cadence, 720-files/day downloader that was **not** the source of the bulk corpus (daily 00:00 synoptic was). `PROJECT_FULL_RESULTS.txt` describes "50 raw OMNI parameters + 15 lag" (actual: 17 raw + 15 lag + 16 rolling + 7 time = 55) and mischaracterizes CRIT-1.

**MAJ-3 — Duplicate CSV column.** `proton_temperature_k` appears twice in `omni_*_lag.csv` headers.

**MAJ-4 — Feature-count mismatch blocks explainability.** Scripts note "RF expects 27 features, scaler provides 50" — feature importance/diagnostic panels were disabled rather than resolved; counts in circulation (27/50/55) are mutually inconsistent.

**MAJ-5 — Split-naming inversion.** Tabular: val=2017-19, test=2020+. Image (`SWP_split`): test=2017-19, val=2020-25. Any future Dataset-B/C work must adopt one convention (recommend train < val < test in time).

**MAJ-6 — No CME data.** The CME phase of the master plan has zero inputs on disk; catalog choice must be confirmed before Phase CME (§15).

**MIN-1** — 1 truncated `.part` (211 Å, 2022-04-30) + 16 manifest failures + ~50/74 missing days → optional re-download.
**MIN-2** — `omni_combined_clean.*` duplicates the 1965 set; `Sample\` duplicates OMNI data a third time.
**MIN-3** — `requirements.txt` covers only the downloader; no venv in this project (ML stack currently available only in `VSSC_SpaceWeather\.venv`).
**MIN-4** — `project_structure.txt` is empty (0 bytes).
**MIN-5** — TCN artifacts unusable (bias ≈ −99 km/s → predicts ≈0); GRU/TCN undertrained on CPU per their own notes.

---

## 8. Model Artifacts Inventory (14 files, 305 MB)

| File | Size | Assessment |
|---|---|---|
| `random_forest_{1,3,6}h_model.save` | 100.0 MB ea | trained; **all three are 1 h models** (CRIT-1) |
| `xgboost_{1,3,6}h_model.save` | 2.2 MB ea | same |
| `lightgbm_{1,3,6}h_model.save` | 1.3 MB ea | same |
| `gru_{1,3,6}h_model.h5` | 0.34 MB ea | trained but underconverged; same target bug |
| `tcn_1h_model.h5` | 0.39 MB | unusable (broken scaling) |
| `omni_scaler.save` | 1.8 KB | StandardScaler, 55 features, fit on train only |

Metrics JSONs (16) cross-checked; RF 1 h test MAE 3.9786 matches `ensemble_results.json` rf_mae. **No persistence baseline JSON exists** (8.67 km/s claim is figure-only). No CME models. No AIA/multimodal models.

---

## 9. Figures & Reports Inventory

- 42 unique figure basenames as PNG + PDF pairs (84 files, 17.3 MB) under `results/{figures,data_analysis?,aia,ensemble,methodology,prediction_diagnostics}` — note both flat `results\figures\*` and grouped `results\figures\{data_analysis,model_comparison}\*` copies exist (another duplication, ~1 MB).
- `results/tables/figure_metric_source.csv` — 62-row figure↔metric provenance table.
- `reports/`: FIGURE_CATALOG.md, FIGURE_VALIDATION.md, OMNI_DATA_INVENTORY.md.
- Honest-claim check: `gen_aia_figs.py` figure explicitly labels AIA as "not trained" — good; `gen_ensemble_figs.py`/`gen_rf_diagnostics.py` state feature importance unavailable — good. However `results/aia/omni_vs_aia_vs_multimodal.*` implies a three-way comparison while only OMNI was trained — must be relabeled when B/C are built or removed from any final report.

---

## 10. Environment & Dependencies

- Project venv: **none**. `requirements.txt`: requests, urllib3, astropy only.
- Available interpreters: system Python 3.13.14 (has astropy 8.0.2; used for FITS validation); `VSSC_SpaceWeather\.venv` Python 3.12.10 (numpy 2.5.4, pandas 2.3.3, scipy 1.18.1, sklearn 1.9.1, xgboost 3.4.1, matplotlib 3.11.2, pyarrow 26.0.0, joblib — no torch/TF/lightgbm confirmed in audit pass; GRU/TCN artifacts imply TF was present at training time elsewhere).
- Hardware target: RTX 3050 4 GB + CPU fallback; current tree models are CPU-trainable (RF dominates disk at 100 MB/model).
- Seed control: not evidenced in training script review (to be fixed in Phase plan).

---

## 11. Documentation Inventory

| Doc | State |
|---|---|
| README.md | exists but **wrong scope** (single-day 2-min downloader) |
| PROJECT_FULL_RESULTS.txt | exists; results summary **contaminated by CRIT-1 + MAJ-2** |
| data_quality_report.md, OMNI_DATA_INVENTORY.md, FIGURE_CATALOG.md, FIGURE_VALIDATION.md | exist; mostly accurate |
| PROJECT_OVERVIEW / METHODOLOGY / DATA_DICTIONARY / PREPROCESSING / MODEL_ARCHITECTURE / TRAINING / EVALUATION / SCIENTIFIC_FINDINGS / LIMITATIONS / REPRODUCIBILITY_GUIDE | **all missing** (master-plan deliverables) |
| tests/ | missing |

---

## 12. Scientific Findings — What Survives the Audit

**Defensible now (pending independent metric recomputation in Phase 1):**
- 1 h-ahead v_sw forecasting from OMNI lags/rolls: RF MAE ≈ 3.98 km/s vs persistence ≈ 8.67 km/s (≈54 % error reduction), test 2020-2026, chronological, no leakage found in feature construction.
- Data facts: 140,496 h OMNI (2010-2026.01), 11,300 daily AIA images, quality flags 0, splits leakage-free.

**Not defensible until retrained/recomputed:** all 3 h/6 h numbers; ensemble; uncertainty ranges; any "multi-horizon" or "95 % R²" headline; any AIA/multimodal comparison; GRU/TCN rankings.

**Never claimable from current code:** CME arrival prediction (module absent), propagation-delay-aware alignment (absent).

---

## 13. Proposed Reorganization (executed 2026-11-22 in amended form — see UPDATE block at top)

Principle: **do not move/rewrite 36 GB of verified raw FITS or any model file in Phase 2.** Reorganize code/metadata around the data and point a central config at existing locations. This satisfies the brief's safe-reorganization goal with zero risk to the corpus.

```
E:\VSSC_Project\AIA 193 & 211\VSSC_SOLAR_WIND_CME_FORECASTING\
├── config\paths.yaml            ← single source of truth (DATA_ROOT → ..\SDO_AIA_Daily_Dataset, MODEL_ROOT, etc.)
├── src\vssc_sw\                 ← refactored modules (data/omni.py, data/aia.py, models/, evaluation/, utils/)
│   └── legacy\                  ← verbatim copies of the 42 original scripts (read-only provenance)
├── reports\project_audit\       ← this audit + checklist + FILE_MOVEMENT_LOG.csv (copied)
├── results\                     ← metrics/figures/reports moved here (originals left in place until verified)
├── tests\                       ← new pytest suite (CRIT-1 regression test, loader tests, split tests)
└── docs\                        ← 10 master-plan documents (written in later phases)

Untouched in place:
  SDO_AIA_Daily_Dataset\         ← raw data stays; referenced via config (optional: later move to E:\ data disk)
  models\                        ← stays until retrained replacements are produced under new results\
  Sample\, VSSC_SpaceWeather\    ← out of scope; noted as reference only
```

Every physical move (if any are later approved) will be logged in `FILE_MOVEMENT_LOG.csv` (original path, new path, file type, reason, verification status). Current log: **zero moves** (state at audit date 2026-11-01; 119 data rows as of 2026-11-23 — see UPDATE block at top).

**Open decision for supervisor — duplicates (CRIT-2), options:**
- **A (recommended):** keep everything now; after retraining completes, run a full-tree MD5 verification of SWP_* vs organized_* and delete only hash-proven copies, logging each batch.
- **B:** move SWP_* + SWP_split to an external archive disk now (logged), freeing ~24.5 GB immediately.
- **C:** leave permanently (costs ~24.5 GB).

---

## 14. Execution Plan (upon approval; phases per master brief)

| Phase | Work | Depends on |
|---|---|---|
| 1 | Create `VSSC_SOLAR_WIND_CME_FORECASTING` skeleton + `config/paths.yaml` + new venv (or document reuse of `VSSC_SpaceWeather\.venv` + install lightgbm/tensorflow as needed); copy audit reports; init FILE_MOVEMENT_LOG | approval |
| 2 | Fix CRIT-1 (per-horizon targets), MAJ-1/3/4 (purge bad JSONs, dedupe CSV column, freeze the 55-feature list), add seeds; regression test asserting 3 h ≠ 1 h metrics | 1 |
| 3 | Retrain RF/XGB/LGBM per horizon (CPU); optional GRU/TCN if TF available on GPU; recompute persistence baselines as JSON; regenerate metrics + affected figures; supersede PROJECT_FULL_RESULTS | 2 |
| 4 | Independent metric recomputation + figure validation (audit script, like prior project) | 3 |
| 5 | OMNI-only documentation set (DATA_DICTIONARY, PREPROCESSING, MODEL_ARCHITECTURE/TRAINING/EVALUATION) | 3 |
| 6 | AIA feature extraction at full overlap scale (5,655 dates × 2 ch; features-only CSV, no image copies; batched, memory-safe) + propagation-delay alignment design | approval of scope |
| 7 | Dataset B (AIA-only) training + evaluation | 6 |
| 8 | Dataset C (multimodal) + rigorous A/B/C comparison incl. delay-aware alignment ablation | 7 |
| 9 | CME module — **blocked on catalog choice** (options: CDAW/wr angel like prior project, DONKI, or local files) | user input |
| 10 | Uncertainty (conformal or quantile), extreme-event evaluation, SHAP | 3–4 |
| 11 | Final report, REPRODUCIBILITY_GUIDE, PROJECT_COMPLETION_REPORT, checklist sign-off | all |

**Estimates:** Phase 3 retraining ≈ minutes–hours on CPU (RF 100 MB/model dominates). Phase 6 feature extraction ≈ 11,300 FITS reads (compressed 1024² floats; ~30–60 s/file single-thread worst case → parallelize 4 workers; output CSV ≪ 1 GB).

---

## 15. Questions for the Supervisor (blocking items bolded)

1. **Approve the audit findings and the Phase 1–4 plan (fix + retrain before any new features)?**
2. **Duplicate storage CRIT-2: option A (verify-then-delete later), B (external archive), or C (keep)?**
3. **CME catalog for Phase 9: CDAW (as in the prior VSSC_SpaceWeather project), NASA DONKI, or supplied files?**
4. Scope of Phase 6: full 5,655-date AIA feature extraction now, or pilot years first (e.g. 2015–2019)?
5. Environment: create a fresh venv under `VSSC_SOLAR_WIND_CME_FORECASTING\`, or formally adopt `VSSC_SpaceWeather\.venv` + add lightgbm/tensorflow?
6. Should `Sample\` be archived/ignored (it duplicates OMNI data and contains a stray pytest cache)?

---

*End of audit. No files were modified, moved, or deleted during this audit. FILE_MOVEMENT_LOG.csv contained headers only at audit date; as of 2026-11-23 it holds 119 verified data rows — 5 package-copy rows (2026-11-19) + 114 rows for the approved reorganization, root cleanup, final consolidation, data-tree restructure and single-folder combine (see UPDATE block at top).* — **UPDATE 2026-11-22 appended; document mirrored at `E:\VSSC_Project\archive\legacy_reports\project_audit\` (canonical copy is inside the main project).**
