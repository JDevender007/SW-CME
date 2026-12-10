# Phase 4 — Independent Deep-Learning Verification (2026-12-09)

Read-only verification. No checkpoint, prediction or artefact was modified.
Probes: `audit/probe_deep.py`, `audit/probe_deep2.py` (scratch space).

## Scope located

| Item | Location |
|---|---|
| Training code | `src/vssc_sw/v2/deep.py` (458 lines), driver `scripts/32_deep_models_v2.py`, CNN-LSTM driver `scripts/45_cnn_lstm.py` |
| Architectures | GRU, LSTM, TCN, Transformer (DEC-040); CNN-LSTM (DEC-069) |
| Checkpoints | `models/v2/deep/*.pt` — **177 files** (`{arm}_{param}_{h}h_{arch}_seed{s}.pt`, 0.19–0.39 MB each) |
| Checkpoint payload | `torch.save({state_dict, config, meta})`; meta = arm/param/horizon/arch/seed/decision |
| Config (frozen) | lookback 24, hidden 64, layers 2, dropout 0.1, lr 1e-3 Adam, batch 256, max_epochs 50, patience 5 (validation-MAE early stopping), MSE loss on z-scored target; seeds {42, 7, 2024} |
| Feature set (base arm) | the 64 causal OMNI features via `assemble_arm` (train medians/z-scores fitted on train only; hourly-regular windows, never crossing split boundaries) |
| Target | direct level `target_<param>_<h>h`, z-scored with train mean/std only, inverted before scoring |
| Saved predictions | `results/predictions/v2/deep/{tag}_{val,test}.parquet` (timestamp, y_true, y_pred) |
| Fit records | `results/exp_19_deep/fits/*.json` + `deep_results.csv` (177 rows) |

Arms in `deep_results.csv`: base (curated subset per DEC-040 gate: gru 34, lstm 22,
tcn 20, transformer 46, cnn_lstm 20) and mm/Vsw-multimodal (gru 7, lstm 5, tcn 5,
transformer 13, cnn_lstm 5) = **177 fits total**. Device workaround documented in code:
cuDNN RNN kernels disabled (`_safe_kernels`) due to a driver teardown crash; numerics
unchanged (verified below: GPU inference matches saved predictions exactly).

## A. Metric recomputation from saved predictions — PASS (all 177 fits)

Every `*_test.parquet` and `*_val.parquet` was reloaded and MAE/RMSE/R² recomputed
independently (numpy, not the project eval module):

| Metric | Max \|recomputed − artefact\| over 177 fits |
|---|---|
| test MAE | 7.1e-15 |
| test RMSE | 7.1e-15 |
| test R² | 1.1e-16 |
| val MAE | 7.1e-15 |
| missing prediction files | 0 |

Persistence-skill and bias figures in `deep_comparisons.csv`/`deep_summary.json` are
derived from these same test values (gate outcome unchanged: deep beats selected trees
in 3/20 tasks; CNN-LSTM selected in 0 — claims C-197/C-200, ledger-verified).

## B. Checkpoint inference — PASS (all 5 architectures, base Vsw+1h seed42)

Test inputs recreated independently via `assemble_arm` on `ds_core` splits:
tensor shape **(52825, 24, 64) float32**, timestamps monotonic. Saved predictions were
aligned by timestamp (52,119/52,119 matched; saved set = finite-target windows).

| Arch | max\|GPU infer − saved\| | max\|CPU infer − saved\| | CPU↔GPU | subset MAE (infer = saved) |
|---|---:|---:|---:|---:|
| gru | **0.000e+00** | 4.4e-05 | 4.4e-05 | 6.4468 |
| lstm | **0.000e+00** | 3.3e-05 | 3.3e-05 | 6.5273 |
| tcn | **0.000e+00** | 3.4e-02 | 3.4e-02 | 7.0730 |
| transformer | **0.000e+00** | 8.4e-03 | 8.4e-03 | 6.5584 |
| cnn_lstm | **0.000e+00** | 7.7e-05 | 7.7e-05 | 6.7031 |

- GPU inference is **bit-exact** vs the saved predictions for every architecture.
- CPU inference differs only by floating-point non-associativity (≤ 0.034 km/s worst
  element, TCN) — deterministic within device is not claimed across devices.
- First probe iteration appeared to mismatch (Δ≈40 km/s) due to comparing unaligned
  row order (saved predictions filter non-finite targets); timestamp alignment resolved
  it exactly. Recorded here so the false alarm is not repeated.

## C. Per-check classification

| Check | LSTM | GRU | TCN | Transformer | CNN-LSTM |
|---|---|---|---|---|---|
| Checkpoint loads (CPU+GPU) | PASS | PASS | PASS | PASS | PASS |
| Inference shapes (B,24,64)→(B,) | PASS | PASS | PASS | PASS | PASS |
| Metrics recomputed from predictions | PASS | PASS | PASS | PASS | PASS |
| Checkpoint inference = saved predictions (GPU) | PASS (exact) | PASS (exact) | PASS (exact) | PASS (exact) | PASS (exact) |
| CPU↔GPU numeric equivalence | WARNING (≤4e-5) | WARNING (≤5e-5) | WARNING (≤0.034) | WARNING (≤0.009) | WARNING (≤8e-5) |
| mm-arm checkpoint inference | NOT TESTED (predictions recomputed PASS; mm test inputs need the AIA merge of stage 32 §261 — same code path as base) | same | same | same | same |

## Verdict

**All five deep-learning families PASS independent verification.** No metric was
replaced or silently altered; every difference found is explained (float
non-associativity across devices; one probe-side alignment error, corrected).
The earlier audit gap AUD-08 (deep metrics not independently recomputed) is closed
for prediction-file recomputation (177/177) and for checkpoint inference on the
base arm (5/5 architectures); mm-arm checkpoint inference remains NOT TESTED.
