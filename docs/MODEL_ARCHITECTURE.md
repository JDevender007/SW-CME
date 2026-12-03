# MODEL ARCHITECTURE (v2)

This document supersedes the v1 architecture note. The v1 design (Dataset A/B/C with 54/52/106 features, GRU and TCN deep models, inverse-MAE ensembles) is **not** what v2 runs; the v1 deep models were never validated and their reported metrics came from the invalidated v1 artefacts (audit D-27). Deep sequence models now exist in v2 as a separate, pre-registered stage (DEC-040, `results/exp_19_deep/`): 3 of 20 tasks pass the all-seed gate against the selected trees. They are additive evidence, not a replacement for the trees described below. What exists now is described below.

## Solar-wind regression (20 tasks)

* Inputs: **64 causal features** — 10 instantaneous L1 state variables, 4 parameters × 6 lags (1/3/6/12/24/48 h), 4 parameters × 3 trailing windows (6/12/24 h) × 2 statistics (mean, std), and 6 calendar encodings.
* Targets: Vsw, Np, |B|, Bz at +1/+3/+6/+12/+24 h.
* Two target forms are always fitted: the level `y(t+h)` and the residual `y(t+h) − y(t)`. The residual form dominates selection because it starts from persistence instead of re-learning it (DEC-021).
* Families:

| Family | Specification |
|---|---|
| Ridge | median impute → standardise → `Ridge(alpha=1.0)` |
| SVR | RBF kernel, `C=10`, `epsilon=0.01`, standardised target, **6,000-row training subsample** (DEC-015) |
| Random Forest | 200 trees, `min_samples_leaf=2`, `n_jobs=-1` |
| XGBoost | 500 trees, lr 0.05, depth 6, subsample 0.8, colsample 0.8, `hist`, `device=cpu` (DEC-046) |
| LightGBM | 600 trees, lr 0.05, 31 leaves, subsample 0.8, colsample 0.8 |

* Device: only XGBoost and the deep stage (DEC-040) have a GPU path. The forests, Ridge and SVR are CPU scikit-learn, and the pinned LightGBM wheel has no CUDA learner. GPU and CPU XGBoost differ numerically, so stage 14 records the device that produced these fits in the `compute` block of `results/exp_03_trees/summary.json` (DEC-046).
* Fits: 3 tree families × 2 target forms × 4 parameters × 5 horizons = **120 fits**, of which **20** were selected on validation: `lightgbm` × 1, `lightgbm_res` × 10, `random_forest` × 2, `random_forest_res` × 3, `xgboost_res` × 4.
* The deep stage (DEC-040) is reported separately from these fits: 3 of 20 tasks pass the all-seed gate against the selected trees above (`results/exp_19_deep/`).

## CME tasks

| Task | Inputs | Models |
|---|---|---|
| Occurrence (6/12/24 h) | the same 64 L1 features | logistic regression, LightGBM classifier (400 trees, 31 leaves) |
| Parameters (speed, width, PA sin/cos) | pre-event 6 h L1 state + previous-day AIA summary + calendar | train median, ridge, LightGBM (400 trees, 31 leaves) |
| Transit time | eruption-time catalogue quantities + pre-event L1 + calendar | median, constant-speed physics (`1 AU / v`), ridge, LightGBM (300 trees, 15 leaves) |
| CME-aware solar wind | 64 L1 features + 5 in-transit CME features | LightGBM (600 trees, 31 leaves), paired against the L1-only arm |

## Uncertainty and calibration

* Split-conformal intervals at 90 % and 80 %, quantile from validation residuals.
* Rolling recalibration: quantile from the first half of test, coverage on the second.
* Isotonic calibration of occurrence probabilities, fitted twice (validation and chronological out-of-fold training) — never on test (DEC-026).
