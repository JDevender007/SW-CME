# Model Architecture

## Solar-wind speed models (Datasets A/B/C)
| Family | Specification |
|---|---|
| Random Forest | 200 trees, `random_state=42`, `n_jobs=-1` (legacy sensitivity check with their exact params: `max_depth=15, min_samples_leaf=2` — reproduced MAE 8.50 ≈ persistence) |
| XGBoost | 500 trees, lr 0.05, depth 6, subsample 0.8, colsample 0.8, `tree_method=hist` |
| LightGBM | 500 trees, lr 0.05, num_leaves 31 |
| GRU | Input (lookback × F) → GRU(64) → Dense(1); lookback 12/24/48 h for 1/3/6 h |
| TCN-lite | 5 × Conv1D(32, k=3, dilation 1→16, same padding) + BN + ReLU → GlobalMaxPool → Dense(1) |
| Ensemble | Per-horizon inverse-val-MAE weights over RF + XGB |

Dataset A: 54 OMNI features. Dataset B: 52 AIA features. Dataset C: 106 (A + B). One independent model per horizon, each trained on its own target.

## CME arrival models
RF/XGB as above on 13 eruption-time features → transit hours. Median-transit baseline for reference. **Architecturally and operationally separate from the v_sw models** (different data, target, split, and metrics).

## Deep-model training details
- Features standardized (train-fit scaler); **targets standardized too** (legacy TCN diverged with raw-scale targets: bias ≈ −99 km/s).
- Adam 1e-3, MSE loss, batch 64, max 40 epochs, early stopping patience 8 on val loss, best weights restored, seeds fixed.
- Metrics computed on sequence-aligned rows (first `lookback` rows of each split excluded).
