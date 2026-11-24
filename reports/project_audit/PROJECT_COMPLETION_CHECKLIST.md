# PROJECT COMPLETION CHECKLIST

**Audit date:** 2026-11-01 — verified by direct file inspection, not by trusting filenames or PROJECT_FULL_RESULTS.txt.
**Legend:** [x] complete & verified · [~] partial / verified-with-defects · [ ] not started · [!] blocked

## A. Data Foundation
- [x] OMNIWeb raw downloads preserved (`raw/Omniweb/raw/*.lst`, 2 files)
- [x] OMNI 2010–2026 clean table (140,496 rows × 24 cols; verified range 2010-01-01 → 2026-01-10; 0 dup timestamps)
- [~] OMNI 1965–2026 clean table (534,960 rows; ~20–40 % NaN pre-1990s; `omni_combined_clean.*` is a redundant duplicate — MIN-2)
- [~] `omni_ml_dataset.parquet` (343,897 rows × 17; earlier iteration, targets precomputed from 1965 base — superseded by lag pipeline)
- [x] SDO/AIA 193 Å daily FITS (5,662 files, 2010-05-13 → 2025-12-31; astropy-validated samples; QUALITY=0)
- [~] SDO/AIA 211 Å daily FITS (5,638 files + 1 truncated `.part` 2022-04-30; 74 missing days vs 50 for 193 — MIN-1)
- [x] Download manifest (`download_manifest_daily.csv`: 11,315 rows; 11,299 verified / 16 failed) + `logs/download_daily.log`
- [~] FITS triplication: organized_* = SWP_* = SWP_split (MD5 spot-checked; ~24.5 GB redundant — CRIT-2, pending decision)
- [x] Image split `SWP_split` (train 2010-16 / test 2017-19 / val 2020-25; 0 cross-split overlap; naming inverted vs tabular — MAJ-5)
- [x] Tabular chronological splits with lag/rolling/time features (`omni_*_lag.csv`, 55 features, scaler train-only)
- [~] Duplicate `proton_temperature_k` column in lag CSVs (MAJ-3)

## B. OMNI Module (Dataset A — 1 h / 3 h / 6 h speed forecasting)
- [x] Feature engineering (15 lags + 16 rolling + 7 time features; targets shift(-h); aligned dropna)
- [~] Model training — **1 h models only are valid**; 3 h/6 h tree & deep models trained on the 1 h target (CRIT-1 `train_models.py:398-400`)
- [~] RF 1 h: test MAE 3.979, R² 0.9941 (provisional; independent recomputation pending Phase 4)
- [~] XGB 1 h 4.733/0.9930 · LGBM 1 h 4.837/0.9928 (provisional)
- [ ] 3 h / 6 h results — **invalid, retrain required**
- [~] GRU 1–6 h (underconverged: test MAE 37.6–69.0) · [~] TCN (broken: bias ≈ −99, unusable)
- [~] Persistence baseline (8.67 km/s claimed; figure exists; no JSON artifact)
- [~] Ensemble RF+XGB (MAE 4.323; worse than RF alone; conflicting `ensemble_horizon.json` with NaN/Inf — MAJ-1)
- [~] Uncertainty (RMSE/MAE heuristic only; identical across horizons due to CRIT-1; no conformal/quantile intervals)
- [ ] Seeds / training config recorded (none found)
- [ ] Tests / regression suite (absent)

## C. AIA Module (Dataset B — image-only forecasting)
- [x] FITS inventory + per-file metadata extraction (`aia_image_inventory.csv`)
- [~] Pilot feature extraction (`aia_omni_merged.csv`, ~200 rows, mean/std/percentile/energy stats)
- [ ] Full-scale AIA feature extraction (5,655 overlap dates × 2 channels) — not run
- [ ] Solar→L1 propagation-delay alignment — not implemented
- [ ] AIA-only model training — none (figure code states "not trained")
- [ ] AIA-only evaluation vs persistence

## D. Multimodal Module (Dataset C)
- [ ] Combined OMNI+AIA feature table (full scale)
- [ ] Fusion model training
- [ ] Rigorous A vs B vs C comparison (current `omni_vs_aia_vs_multimodal` figure is illustrative only)
- [ ] Delay-aware alignment ablation

## E. CME Module
- [!] CME catalog acquisition — **blocked: no CME data in project; catalog choice pending (question 3)**
- [ ] CME feature engineering
- [ ] Arrival-time model + validation (separate from speed model — no conflation)
- [ ] Timing-error distribution + baselines

## F. Cross-Cutting Quality
- [~] Figures: 42 PNG+PDF pairs exist; several generated from reported metrics, not raw predictions; some duplicated between `results/figures/` and subfolders; 3-way comparison figure must be relabeled after B/C exist
- [~] Figure provenance table (`figure_metric_source.csv`, 62 rows)
- [ ] Independent metric recomputation harness (as in prior VSSC_SpaceWeather project)
- [ ] Explainability (SHAP) — absent; built-in importances disabled due to 27-vs-50 feature mismatch (MAJ-4)
- [ ] Extreme-event / quiet-vs-disturbed quantitative evaluation (figure only)
- [ ] Central config with relative paths (hardcoded `E:\` paths currently)
- [ ] Project venv + complete requirements.txt (downloader-only today — MIN-3)
- [ ] Empty `project_structure.txt` (MIN-4)

## G. Documentation & Reporting (master-plan deliverables)
- [~] README.md (wrong scope: 2-min downloader, not the daily corpus actually used — MAJ-2)
- [~] PROJECT_FULL_RESULTS.txt (contaminated by CRIT-1 + MAJ-2; must be superseded)
- [x] data_quality_report.md · [x] OMNI_DATA_INVENTORY.md · [x] FIGURE_CATALOG.md · [x] FIGURE_VALIDATION.md
- [x] PROJECT_AUDIT.md (this folder) · [x] PROJECT_COMPLETION_CHECKLIST.md · [x] FILE_MOVEMENT_LOG.csv (headers only — zero moves)
- [ ] PROJECT_OVERVIEW.md
- [ ] PROJECT_METHODOLOGY.md
- [ ] DATA_DICTIONARY.md
- [ ] DATA_PREPROCESSING.md
- [ ] MODEL_ARCHITECTURE.md / MODEL_TRAINING.md / MODEL_EVALUATION.md
- [ ] SCIENTIFIC_FINDINGS.md (after Phase 3–4 retraining)
- [ ] LIMITATIONS_AND_FUTURE_WORK.md
- [ ] REPRODUCIBILITY_GUIDE.md
- [ ] reports/final_report/PROJECT_COMPLETION_REPORT.md

## H. Housekeeping
- [ ] Reorganization into `VSSC_SOLAR_WIND_CME_FORECASTING/` — **awaiting approval** (proposal in PROJECT_AUDIT.md §13)
- [ ] Every future move logged in FILE_MOVEMENT_LOG.csv
- [ ] Optional: re-download 16 failed / 1 incomplete AIA file + missing days (MIN-1)
- [ ] Decision on `Sample\` directory (duplicate OMNI prototype — question 6)

---
**Overall completion vs master plan: ~35 %.** Data foundation and 1 h OMNI models are real; 3 h/6 h results must be retrained (CRIT-1); Datasets B/C and the CME module have not been built. No work is marked complete that was not verified against actual files.
