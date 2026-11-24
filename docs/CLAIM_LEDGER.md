# CLAIM LEDGER

Every scientific claim in any report, figure caption or paper draft must have a row here.
A claim without a row must not appear in the paper (§0.3).

**Evidence labels:** `[VERIFIED-CODE]` `[VERIFIED-DATA]` `[VERIFIED-MODEL]` `[VERIFIED-RESULT]` `[LITERATURE]` `[INFERRED]` `[ASSUMED]` `[NOT-AVAILABLE]`

**Status values:** `AUDITED` (re-verified in Phase 1) · `PENDING` (experiment not run) · `SUPERSEDED` · `REJECTED`

---

## Part A — claims inherited from the pre-v2 pipeline, re-verified in Phase 1

| ID | Claim | Evidence file | Metric and value | Test period | Label | Status |
|---|---|---|---|---|---|---|
| C-001 | LightGBM forecasts Vsw at +1 h with MAE 8.397 km/s | `results/predictions/lightgbm_1h_test.parquet`, `results/metrics/lightgbm_1h_metrics.json` | MAE 8.397196, R² 0.98003, n=47,747 | 2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | AUDITED |
| C-002 | LightGBM +3 h MAE | same family | 14.758250 km/s, R² 0.9436 | as above | `[VERIFIED-RESULT]` | AUDITED |
| C-003 | LightGBM +6 h MAE | same family | 21.236132 km/s, R² 0.8882 | as above | `[VERIFIED-RESULT]` | AUDITED |
| C-004 | Persistence +1 h baseline | `results/metrics/persistence_1h_metrics.json` | MAE 8.483423, R² 0.98124 | as above | `[VERIFIED-RESULT]` | AUDITED |
| C-005 | Best tree model beats persistence at +1 h | C-001 vs C-004 | 100×(8.483−8.397)/8.483 = **+1.0 %** | as above | `[VERIFIED-RESULT]` | AUDITED |
| C-006 | AIA-only features (193+211) cannot predict Vsw | `B_random_forest_1h_metrics.json` | MAE 77.367, **R² −0.133** | as above | `[VERIFIED-RESULT]` | AUDITED |
| C-007 | Fusing AIA statistics does not beat OMNI-only | `dataset_comparison.json`, common rows | 1 h: A 8.483 vs C 9.014; 6 h: A 21.524 vs C 25.228 | n=46,339 common | `[VERIFIED-RESULT]` | AUDITED |
| C-008 | Dataset B and Dataset C parquet files are byte-identical | SHA-256 of `dataset_{B,C}_{train,val,test}.parquet` | 3/3 identical | — | `[VERIFIED-DATA]` | AUDITED |
| C-009 | Dataset C contains no CME columns | `data/processed/dataset_C_feature_cols.json` | 0 of 106 columns match CME/event/arrival | — | `[VERIFIED-DATA]` | AUDITED |
| C-010 | CME transit time is predictable but weakly, with a small test set | `cme_summary.json` | RF MAE 24.98 h, R² 0.172, **n=21** | 2015-08 → 2017-08 | `[VERIFIED-RESULT]` | AUDITED |
| C-011 | Conformal intervals are slightly under-covered | `uncertainty_conformal.json` | nominal 0.90 → observed 0.853–0.894 | as above | `[VERIFIED-RESULT]` | AUDITED |
| C-012 | The verification harness reproduces all saved metrics | `results/logs/all_verification.json` | 121 checks, 0 failed | — | `[VERIFIED-RESULT]` | AUDITED |

## Part B — claims that are NOT allowed yet

| ID | Would-be claim | Why blocked | Status |
|---|---|---|---|
| X-001 | "CME information improves solar-wind forecasting" | The CME-aware experiment has never been run (D-11) | PENDING |
| X-002 | "Multimodal AIA fusion improves +6 h MAE" | A/B/C naming is misleading; B≡C (C-008) | REJECTED |
| X-003 | "The model reaches 98 % accuracy on all targets" | Physically unattainable for Np/|B|/Bz/CME without leakage (DEC-010) | REJECTED |
| X-004 | "CME arrival prediction is operationally useful" | n=21, no CI, 47.5 % heuristic labels (D-09, D-23) | PENDING |
| X-005 | "Feature importance shows Bz drives the forecast" | Importance ≠ causation (§22.15); stage 07 never produced the file (D-14) | PENDING |

## Part C — new claims (populated as phases complete)

| ID | Claim | Evidence file | Metric and value | Test period | Label | Status |
|---|---|---|---|---|---|---|
| — | *(filled in Phases 5–8)* | | | | | |
