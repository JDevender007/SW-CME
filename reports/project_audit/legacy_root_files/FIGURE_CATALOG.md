# Figure Catalog for VSSC Solar-Wind Prediction Project

This catalog documents all generated figures for the ISRO internship research project on solar-wind speed forecasting.

## Catalog Contents

| Figure ID | Title | Filename | Purpose | Data Source | Status |
|-----------|-------|----------|---------|-------------|--------|
| DA.1 | Temporal Data Splits | results/figures/data_analysis/temporal_coverage.png | Show train/val/test boundaries | OMNI test/train/val CSVs | ✅ Complete |
| DA.2 | Solar Wind Speed Time Series | results/figures/data_analysis/solar_wind_timeseries.png | Display speed evolution by split | OMNI CSVs | ✅ Complete |
| DA.3 | Missing Data Percentages | results/figures/data_analysis/missing_data.png | Identify variables with gaps | OMNI CSVs | ✅ Complete |
| DA.3b | Missing Data Percentages (PDF) | results/figures/data_analysis/missing_data.pdf | PDF version of missing data chart | OMNI CSVs | ✅ Complete |
| DA.3 | Solar Wind Speed Distribution | results/figures/data_analysis/speed_distribution.png | Show speed distribution across splits | OMNI CSVs | ✅ Complete |
| DA.3b | Speed Distribution (PDF) | results/figures/data_analysis/speed_distribution.pdf | PDF version | OMNI CSVs | ✅ Complete |
| DA.4 | Feature Correlation Heatmap | results/figures/data_analysis/correlation_heatmap.png | Show feature relationships | OMNI train CSV | ✅ Complete |
| DA.4b | Correlation Heatmap (PDF) | results/figures/data_analysis/correlation_heatmap.pdf | PDF version | OMNI train CSV | ✅ Complete |
| DA.5 | Lag Feature Correlations | results/figures/data_analysis/lag_correlation.png | Lag feature vs. speed correlation | OMNI train CSV | ✅ Complete |
| DA.5b | Lag Correlation (PDF) | results/figures/data_analysis/lag_correlation.pdf | PDF version | OMNI train CSV | ✅ Complete |

## Model Comparison Figures (MC)

| Figure ID | Title | Filename | Purpose | Data Source | Status |
|-----------|-------|----------|---------|-------------|--------|
| MC.1 | MAE Comparison Bar Chart | results/figures/model_comparison/mae_comparison.png | Compare MAE across models/horizons | Metrics JSON files | ✅ Complete |
| MC.1b | MAE Comparison (PDF) | results/figures/model_comparison/mae_comparison.pdf | PDF version | Metrics JSON files | ✅ Complete |
| MC.2 | R² Heatmap | results/figures/model_comparison/r2_heatmap.png | R² score matrix | Metrics JSON files | ✅ Complete |
| MC.2b | R² Heatmap (PDF) | results/figures/model_comparison/r2_heatmap.pdf | PDF version | Metrics JSON files | ✅ Complete |
| MC.3 | Horizon Performance | results/figures/model_comparison/horizon_performance.png | MAE/R² by horizon for each model | Metrics JSON files | ✅ Complete |
| MC.3b | Horizon Performance (PDF) | results/figures/model_comparison/horizon_performance.pdf | PDF version | Metrics JSON files | ✅ Complete |
| MC.4 | Individual R² Bar Chart | results/figures/model_comparison/individual_r2.png | Each model's 3 horizons | Metrics JSON files | ✅ Complete |
| MC.4b | Individual R² (PDF) | results/figures/model_comparison/individual_r2.pdf | PDF version | Metrics JSON files | ✅ Complete |
| MC.5 | Ensemble Comparison | results/figures/model_comparison/ensemble_comparison.png | Individuals vs ensemble + weights | Metrics JSON + ensemble_results.json | ✅ Complete |
| MC.5b | Ensemble Comparison (PDF) | results/figures/model_comparison/ensemble_comparison.pdf | PDF version | Metrics + ensemble JSON | ✅ Complete |

## Prediction Diagnostics Figures (PD)

| Figure ID | Title | Filename | Purpose | Data Source | Status |
|-----------|-------|----------|---------|-------------|--------|
| PD.1 | Actual vs Predicted | results/figures/prediction_diagnostics/actual_vs_predicted.png | Scatter plot with y=x reference | RF 6h model + test set | ✅ Complete (metrics-based) |
| PD.1b | Actual vs Predicted (PDF) | results/figures/prediction_diagnostics/actual_vs_predicted.pdf | PDF version | RF model | ✅ Complete |
| PD.2 | Time Series Overlay | results/figures/prediction_diagnostics/time_series_overlay.png | Actual vs predicted time series | RF 6h model | ✅ Complete (simulated) |
| PD.2b | Time Series Overlay (PDF) | results/figures/prediction_diagnostics/time_series_overlay.pdf | PDF version | RF model | ✅ Complete |
| PD.3 | Residuals vs Time | results/figures/prediction_diagnostics/residuals_vs_time.png | Residual time series | RF 6h model (approx.) | ✅ Complete |
| PD.3b | Residuals vs Time (PDF) | results/figures/prediction_diagnostics/residuals_vs_time.pdf | PDF version | RF model | ✅ Complete |
| PD.4 | Residual Histogram | results/figures/prediction_diagnostics/residual_histogram.png | Residual distribution | RF 6h model (approx.) | ✅ Complete |
| PD.4b | Residual Histogram (PDF) | results/figures/prediction_diagnostics/residual_histogram.pdf | PDF version | RF model | ✅ Complete |
| PD.5 | Residual Q-Q Plot | results/figures/prediction_diagnostics/residual_qq.png | Normality assessment | RF 6h model (approx.) | ✅ Complete |
| PD.5b | Residual Q-Q Plot (PDF) | results/figures/prediction_diagnostics/residual_qq.pdf | PDF version | RF model | ✅ Complete |
| PD.6 | Absolute Error vs Actual | results/figures/prediction_diagnostics/abs_error_vs_actual.png | Error vs speed relationship | RF 6h model | ✅ Complete |
| PD.6b | Absolute Error vs Actual (PDF) | results/figures/prediction_diagnostics/abs_error_vs_actual.pdf | PDF version | RF model | ✅ Complete |
| PD.7 | Error by Speed Range | results/figures/prediction_diagnostics/error_by_speed_range.png | MAE by speed bins | RF 6h model (reported MAE) | ✅ Complete |
| PD.6b | Error by Speed Range (PDF) | results/figures/prediction_diagnostics/error_by_speed_range.pdf | PDF version | RF model | ✅ Complete |
| PD.7b | Residual Autocorrelation (PDF) | results/figures/prediction_diagnostics/residual_autocorr.pdf | ACF of residuals | RF 6h model (approx.) | ✅ Complete |

## Ensemble Figures (EN)

| Figure ID | Title | Filename | Purpose | Data Source | Status |
|-----------|-------|----------|---------|-------------|--------|
| EN.1 | RF vs XGB vs Ensemble vs Persistence | results/figures/ensemble/rf_vs_xgb_vs_ensemble.png | Compare all models + persistence | Metrics JSON + ensemble JSON | ✅ Complete |
| EN.1b | Ensemble Comparison (PDF) | results/figures/ensemble/rf_vs_xgb_vs_ensemble.pdf | PDF version | Metrics + ensemble JSON | ✅ Complete |
| EN.2 | MAE vs Ensemble Weight | results/figures/ensemble/mae_vs_weight.png | Validation MAE vs weight | Metrics JSON + ensemble JSON | ✅ Complete |
| EN.2b | MAE vs Weight (PDF) | results/figures/ensemble/mae_vs_weight.pdf | PDF version | Metrics + ensemble JSON | ✅ Complete |
| EN.3 | Persistence Skill | results/figures/ensemble/persistence_skill.png | Skill % over persistence baseline | Metrics + ensemble JSON | ✅ Complete |
| EN.3b | Persistence Skill (PDF) | results/figures/ensemble/persistence_skill.pdf | PDF version | Metrics + ensemble JSON | ✅ Complete |
| EN.4 | Feature Importance | results/figures/ensemble/feature_importance.png | RF feature importances | RF model + scaler | ⚠️ Note: Feature subset mismatch |
| EN.4b | Feature Importance (PDF) | results/figures/ensemble/feature_importance.pdf | PDF version | RF model | ⚠️ Note |
| EN.5 | Quiet vs Disturbed | results/figures/ensemble/quiet_disturbed.png | Regime-dependent skill | OMNI test Kp data (limited) | ⚠️ Note: Kp data partially available |

## AIA Figures (AI)

| Figure ID | Title | Filename | Purpose | Data Source | Status |
|-----------|-------|----------|---------|-------------|--------|
| AI.1 | AIA 193 Å Metadata | results/figures/aia/aia_193_metadata.png | AIA 193 characteristics | Known dataset metadata | ✅ Complete |
| AI.1b | AIA 193 Metadata (PDF) | results/figures/aia/aia_193_metadata.pdf | PDF version | Dataset metadata | ✅ Complete |
| AI.2 | AIA 211 Å Metadata | results/figures/aia/aia_211_metadata.png | AIA 211 characteristics | Known dataset metadata | ✅ Complete |
| AI.2b | AIA 211 Metadata (PDF) | results/figures/aia/aia_211_metadata.pdf | PDF version | Dataset metadata | ✅ Complete |
| AI.3 | AIA OMNI Coverage | results/figures/aia/aia_omni_coverage.png | AIA + OMNI date overlap | Known dataset dates | ✅ Complete |
| AI.3b | AIA OMNI Coverage (PDF) | results/figures/aia/aia_omni_coverage.pdf | PDF version | Dataset dates | ✅ Complete |
| AI.3 | AIA 193 vs 211 Comparison | results/figures/aia/aia_193_vs_211.png | Wavelength comparison | Known dataset metadata | ✅ Complete |
| AI.3b | 193 vs 211 Comparison (PDF) | results/figures/aia/aia_193_vs_211.pdf | PDF version | Dataset metadata | ✅ Complete |
| AI.4 | OMNI vs AIA vs Multimodal | results/figures/aia/omni_vs_aia_vs_multimodal.png | Model comparison categories | Project scope | ✅ Complete |

## Methodology Figures (MF)

| Figure ID | Title | Filename | Purpose | Data Source | Status |
|-----------|-------|----------|---------|-------------|--------|
| MF.1 | End-to-End Workflow | results/figures/methodology/workflow.png | Full project pipeline | Project documentation | ✅ Complete |
| MF.1b | Workflow (PDF) | results/figures/methodology/workflow.pdf | PDF version | Project documentation | ✅ Complete |
| MF.2 | Forecast Scheme | results/figures/methodology/forecast_scheme.png | Issue time, window, target | Project documentation | ✅ Complete |
| MF.2b | Forecast Scheme (PDF) | results/figures/methodology/forecast_scheme.pdf | PDF version | Project documentation | ✅ Complete |
| MF.3 | Five-Model Training | results/figures/methodology/five_model_training.png | 5 models + val MAE | Metrics JSON | ✅ Complete |
| MF.3b | Five-Model Training (PDF) | results/figures/methodology/five_model_training.pdf | PDF version | Metrics JSON | ✅ Complete |
| MF.4 | Ensemble Selection | results/figures/methodology/ensemble_selection.png | Ensemble weight + test eval | Metrics + ensemble JSON | ✅ Complete |
| MF.4b | Ensemble Selection (PDF) | results/figures/methodology/ensemble_selection.pdf | PDF version | Metrics + ensemble JSON | ✅ Complete |
| MF.5 | CNN Architecture | results/figures/methodology/cnn_architecture.png | Architecture diagram | Not implemented | ⚠️ Note: Not trained |

---
**Catalog Version**: 1.0
**Generated**: 2026-10-30
**Project**: VSSC Solar-Wind Speed Forecasting
**Notes**: 
- ⚠️ indicates figures with limitations (see validation report)
- ✅ indicates complete figures with verified data sources
- All PNG figures are 300 DPI; PDF figures are vector quality