# Model Evaluation

## Metrics
MAE, RMSE, R², bias on each split; every number in `results/metrics/*.json` is **recomputed by stage 03** from `results/predictions/*.parquet` (tolerance 1e-9). Skill vs persistence = 1 − MAE_model / MAE_persistence on test.

## Baselines
- **Persistence** for v_sw (predict current speed for future speed) — the physically meaningful reference; models are only interesting if they beat it.
- **Train-median transit** for CMEs.

## Fair A/B/C comparison
Datasets B and C only exist on rows with a matched AIA image. Therefore the headline comparison table (`dataset_comparison.json`, `fig05`) evaluates A, B, C and C-naive models on the **exact same test rows** (common support), per horizon. Full-test A metrics are reported separately for completeness.

## Uncertainty
Split-conformal 90 % intervals (validation residuals, finite-sample quantile). Reported: empirical test coverage, mean interval width, RMSE/MAE ratio. Nominal 90 % coverage is checked per model/horizon by stage 03 (accept band 75–99 %).

## Extreme events
Test rows binned by actual future speed (< 400 / 400–600 / > 600 km/s); MAE per bin per horizon (storm bins matter operationally and get their own figure).

## CME evaluation
Transit-time MAE/RMSE/R²/bias vs the median baseline on a chronological test tail; error distribution figure; scope note enforced in artifacts ("separate from v_sw forecasting").

## Legacy-metric invalidation (why numbers changed)
The legacy metrics files (e.g. `random_forest_1h_metrics.json`, written 2026-10-30 00:43) **pre-date** the feature CSVs they claim to evaluate (written 2026-10-30 23:22) and the model binaries (23:39). Independent retraining on the current CSVs — including with the legacy authors' exact RF hyperparameters — yields test MAE ≈ 8.50 km/s ≈ persistence (8.48). The legacy headline (MAE 3.98, R² 0.994) is therefore irreproducible and superseded by the figures/metrics in this project. See `reports/RESEARCH_REPORT.md` (v2) and `docs/DECISION_LOG.md`.
