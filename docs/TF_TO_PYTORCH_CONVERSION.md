# TensorFlow → PyTorch Conversion (Deep Models)

**Date:** 2026-11-03 · **Scope:** `VSSC_SOLAR_WIND_CME_FORECASTING` only (legacy `train_models.py` / `train_omni.py` left untouched as audit record) · **Decision:** retrain after conversion; supersede TF metrics (documented here).

## Why

- Native Windows TensorFlow ≥2.11 is **CPU-only** (`GPUs: []`); PyTorch 2.11.0+cu128 detects the **RTX 3050 (CUDA)** → GPU training.
- Single framework for the deep models; tree models (RF/XGB/LGBM) are unaffected (scikit-learn/xgboost/lightgbm — no DL framework).

## What changed

| Item | Before (TF/Keras) | After (PyTorch) |
|---|---|---|
| Code | `src/vssc_sw/models/deep.py` (keras) | same file rewritten (`nn.GRU` / `nn.Conv1d`), same public API `train_deep(name)` — `scripts/02b_train_deep.py` unchanged |
| Saved models | `models/omni_{gru,tcn}_{h}h.keras` | `models/omni_{gru,tcn}_{h}h.pt` (state_dict + feature list + fitted scaler params) |
| Device | CPU (TF Windows limitation) | CUDA GPU, CPU fallback |

## What did NOT change (deliberate equivalence)

- Architectures: GRU(64)→Dense(1); TCN-lite = 5×[pad(same)→Conv1d(32,k=3,d=2^i)→BatchNorm→ReLU]→GlobalMaxPool→Dense(1)
- Lookbacks {1h:12, 3h:24, 6h:48}, per-horizon targets, StandardScaler on X and y (train-split fit), Adam lr=1e-3, MSE, batch 64, ≤40 epochs, early stopping patience 8 with best-weight restore, seed 42
- Output formats: `results/metrics/{gru,tcn}_{h}h_metrics.json`, `results/predictions/{gru,tcn}_{h}h_{val,test}.parquet` (sequence-aligned rows) — Stage-03 verification and conformal reuse them unchanged

## Results: TF (superseded) vs PyTorch (current) — test set

| Horizon | GRU TF | **GRU PyTorch** | TCN TF | **TCN PyTorch** |
|---|---:|---:|---:|---:|
| 1h MAE (km/s) | 13.008 | **12.684** | 13.642 | **13.083** |
| 3h MAE (km/s) | 18.325 | **17.826** | 19.709 | **18.665** |
| 6h MAE (km/s) | 24.315 | **23.810** | 29.426 | **26.463** |

PyTorch retrains improve slightly at every horizon (same data/targets/splits). Both deep models remain worse than the tree ensemble (RF 8.56/15.06/21.66).

## Retrain record

- GRU: 2026-11-03 17:25–17:27 (GPU, ~47s/36s/53s per horizon), log `results/logs/stage02b_pytorch.log`
- TCN: 2026-11-03 17:36–17:53 (GPU, ~324–359s per horizon), log `results/logs/stage02b_tcn.log`
- Conformal intervals regenerated (gru/tcn coverage 0.854–0.868 at nominal 0.90)
- **Stage 03 verification after conversion: 112/112 passed** (all metrics recomputed from prediction parquets)
- Old TF artifacts retained: `models/omni_{gru,tcn}_{h}h.keras` (not deleted); old TF metrics values recorded in the table above (metrics JSONs now overwritten with `framework: pytorch` + `supersedes` fields)

## Loading a converted model

```python
import torch, sys
sys.path.insert(0, "src")
from vssc_sw.models.deep import _build_gru, _build_tcn   # or _build_tcn

ckpt = torch.load("models/omni_gru_1h.pt", weights_only=False)
model = (_build_gru if ckpt["model_name"] == "gru" else _build_tcn)(
    ckpt["lookback"], ckpt["n_features"])
model.load_state_dict(ckpt["model_state"]); model.eval()
# inputs must be scaled: (X - ckpt["x_mean"]) / ckpt["x_scale"],
# y inverse: y_km_s = z * ckpt["y_scale"] + ckpt["y_mean"]
```
