# Project Overview — Integrated ML Framework for Solar Wind Forecasting and CME Arrival Prediction

**Project root:** `VSSC_SOLAR_WIND_CME_FORECASTING/`
**Status:** v1 pipeline complete and audited; **v2 rebuild in progress** (see `docs/CLAIM_LEDGER.md` and `docs/DECISION_LOG.md`). The previously cited `reports/PROJECT_COMPLETION_REPORT.md` does not exist and the reference was removed on 2026-11-24.
**Replaces:** the legacy prototype (now preserved read-only under `archive/` — `Sample/`, `legacy_models/`, `legacy_results/`, `legacy_reports/`), whose metrics were invalidated by audit (see `reports/project_audit/PROJECT_AUDIT.md`).

## Objectives
1. Forecast solar-wind speed at L1 at 1, 3 and 6 hours ahead using in-situ OMNI features (Dataset A).
2. Forecast the same targets from SDO/AIA coronal images alone (Dataset B, 193 Å + 211 Å daily images).
3. Fuse both modalities with propagation-delay-aware alignment (Dataset C) and compare A vs B vs C rigorously on identical test rows.
4. Predict CME arrival (transit time) from eruption-time CDAW catalog features as a **separate** module.
5. Quantify uncertainty (split-conformal), evaluate extreme events, and provide reproducible artifacts.

## Data
| Source | Content | Coverage |
|---|---|---|
| NASA OMNIWeb (hourly) | 24 plasma/field/index parameters | 2010-01-01 → 2026-01-10 (140,496 rows) |
| SDO/AIA via JSOC daily synoptic | 00:00 UTC images, 193 Å & 211 Å, 1024×1024 compressed FITS | 2010-05-13 → 2025-12-31 (11,300 files) |
| CDAW CME catalog + ICME matches | 42,342 CMEs; 623 matched events with transit times | 1996 → 2026 (project scope 2010–2025) |

Raw data lives read-only in `data/raw/SDO_AIA_Daily_Dataset/` and `data/raw/cme/` (copied from the validated prior-project pipeline; provenance in `FILE_MOVEMENT_LOG.csv`).

## Headline honest findings (recomputed, verified)
- Solar-wind speed at 1 h ahead is **persistence-dominated**: the best model (LightGBM, test MAE 8.40 km/s) improves on persistence (8.48 km/s) by only ~1 %. At 3 h/6 h, models achieve 3–6 % skill over persistence.
- The legacy project's claimed "R² = 0.994, MAE = 3.98 km/s" is **irreproducible** from the current data files (metrics artifacts pre-date the data they claim to evaluate; independent retraining with the authors' exact hyperparameters yields MAE 8.50 km/s ≈ persistence). All results in this project supersede the legacy numbers.
- AIA-image features (Dataset B) and multimodal fusion (Dataset C) are evaluated on identical common test rows with explicit propagation-delay ablation; results and figures show exactly how much (if anything) images add.
- CME transit-time prediction is a separate model family; its timing errors are never conflated with the v_sw forecast.

## Layout
```
VSSC_SOLAR_WIND_CME_FORECASTING/
├── config/paths.yaml      # single source of truth for every path
├── src/vssc_sw/           # library (data, models, evaluation)
├── scripts/               # 01..09 stage entry points
├── tests/                 # pytest (CRIT-1 regression, leakage, physics checks)
├── data/processed/        # derived tables only (raw data never modified)
├── models/                # trained artifacts (this project's models)
├── results/{metrics,predictions,figures,logs}
├── reports/               # audit + completion report + movement log
└── docs/                  # 10-documentation set
```

## Reproduce everything
```powershell
cd "E:\VSSC_Project\VSSC_SOLAR_WIND_CME_FORECASTING"
python scripts/09_run_all.py          # runs stages 01..08 in order
python -m pytest tests -q             # regression suite
```
