# Model Training

## Orchestration
`python scripts/09_run_all.py` executes:
1. `01_prepare_omni` — validate/clean splits; MAJ-3 fix; CRIT-1 target-distinctness evidence.
2. `02_train_omni` — Dataset A trees per horizon + persistence + ensemble; asserts horizons differ.
3. `02b_train_deep` — GRU + TCN per horizon (CPU).
4. `04_extract_aia` — full FITS feature extraction (parallel, resumable).
5. `05_train_abc` — Datasets B/C + τ=0 ablation + common-test comparison.
6. `06_train_cme` — CME transit-time models.
7. `07_uncertainty_importance` — conformal intervals + permutation/SHAP importance.
8. `03_verify_omni` — independent recomputation of every metric from predictions.
9. `08_figures` — all PNG (300 dpi) + PDF figures.

## Reproducibility controls
- Global seed 42 (numpy / sklearn / xgboost / lightgbm / pytorch).
  Deep models use PyTorch since 2026-11-03 (see `TF_TO_PYTORCH_CONVERSION.md`).
- All hyperparameters in `config/paths.yaml` (no hidden defaults in code paths that matter).
- Scalers fit on training split only; saved models include the full fitted estimator (joblib / torch checkpoint with embedded scaler params).
- Prediction parquets persisted for val and test for every model so metrics are recomputable without reloading models.

## Runtime notes (this machine: Ryzen 7 6800HS, 16 GB, RTX 3050 4 GB)
- Tree stage ≈ 4 min total; AIA extraction ≈ tens of minutes (I/O bound, 4 workers); deep stage ≈ tens of minutes on CPU (TensorFlow on native Windows is CPU-only; GPU would require WSL2/DirectML — documented, not required).
- Jobs > 10 min run detached with logs in `results/logs/`.

## Failure/restart policy
Every stage is idempotent: outputs are rewritten wholly; AIA extraction resumes from the existing parquet. `run_all_summary.json` records per-stage return codes and durations.
