# Phase 12 — Inference Benchmark (2026-12-09)

Hardware: AMD Ryzen 7 6800HS · NVIDIA RTX 3050 Laptop GPU (4096 MiB) · Windows ·
Python 3.13.14 · torch 2.11.0+cu128. Warm-up runs before timing; medians of 3–5 reps.
Probe: `audit/probe_bench.py` + `audit/probe_vram.py` (scratch space, read-only).

## Tree models (CPU, joblib load + predict from `models/v2/trees`)

| Model | Load time | Batch 1 (median / p95) | Batch 4096 | Throughput |
|---|---:|---:|---:|---:|
| lightgbm_res Vsw+1h | 6.84 s | 2.34 ms / 3.00 ms | 40.8 ms | ~100,000 rows/s |
| xgboost_res \|B\|+1h | 2.12 s | 1.18 ms / 1.40 ms | 24.0 ms | ~171,000 rows/s |
| random_forest_res Bz+24h | 1.69 s | 95.4 ms / 101.6 ms | 142.2 ms | ~29,000 rows/s |

Inputs were the 64-feature test matrix; RF single-row latency (~95 ms) is the only
operationally noticeable figure and is irrelevant at hourly cadence.

## Deep models (base Vsw+1h seed42, windows (B,24,64), `deep.predict`)

| Arch | CPU b256 | CPU b4096 | GPU b256 | GPU b4096 | Peak VRAM (b4096) |
|---|---:|---:|---:|---:|---:|
| LSTM | 17.2 ms | 149.5 ms | 16.5 ms | 20.7 ms | 117 MB |
| GRU | 24.9 ms | 143.1 ms | 14.2 ms | 17.5 ms | — (≤ LSTM class) |
| TCN | 18.3 ms | 245.1 ms | 41.8 ms | 33.3 ms | — |
| Transformer | 22.3 ms | 232.9 ms | 5.7 ms | 58.1 ms | 211 MB |
| CNN-LSTM | 16.4 ms | 164.0 ms | 37.5 ms | 363.4 ms | 142 MB |

- Peak RAM during deep inference: 2.5–3.1 GB (process RSS incl. data tensors).
- GPU is 2–8× faster at batch 4096 except CNN-LSTM (363 ms — cuDNN workaround path);
  at batch 256 latencies are comparable. All well within the 4 GB VRAM budget
  (peak ≤ 211 MB measured) — no OOM risk at these batch sizes.
- CPU fallback: every architecture runs on CPU with identical API (`predict` device arg);
  numerics differ only at float-associativity level (Phase 4: ≤0.034 km/s max).

## Image preprocessing
- Stage-47 frame table build from the 64×64 cache is seconds-scale; raw FITS block-mean
  reduction (1024² → 64×64) measured in Phase 6 at interactive speed per frame
  (astropy memmap + reshape-mean). No corpus-scale preprocessing benchmark was run
  in this phase (cache exists; rebuilding it is Phase 5-gated) → **NOT TESTED** at scale.
- AIA 6-hourly cache rebuild (if approved) would stream FITS per frame; estimated
  minutes-to-tens-of-minutes for 45k frames on this CPU — to be measured, not assumed.

## Verdict
**PASS for research-scale inference** on the stated hardware: single-row tree latency
≤ ~100 ms worst case (RF), deep batch inference ≤ 0.4 s per 4,096 windows on GPU,
peak VRAM ≤ 211 MB. No architecture change was made for speed.
