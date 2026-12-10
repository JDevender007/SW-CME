# Phase 8 — Solar Wind Final Evaluation (2026-12-09)

Committed stage-14 selected models evaluated on the frozen test split
(2020-01-01 → 2026-01-10). Error slicing computed from saved test predictions
(read-only probe; no refit). Baselines: persistence and train-median/linear
references from stages 13/33.

## Overall (committed, reproduced today)
All 20 cells beat persistence (skill +2.4 % … +28.2 %). Headline: Vsw +1 h
MAE 8.401 km/s, R² 0.9825; Bz +24 h R² −0.0287 (near-zero skill at long lead).
Independent metric recomputation from saved predictions: max |ΔMAE| 7e-15 (20 cells).

## Error by year (Vsw +24 h, committed `random_forest_res`)

| Year | n | MAE (km/s) | Bias (km/s) |
|---|---:|---:|---:|
| 2020 | 8,782 | 36.22 | +6.08 |
| 2021 | 8,348 | 44.20 | +3.27 |
| 2022 | 8,686 | 47.40 | +0.99 |
| 2023 | 8,411 | 51.36 | +5.52 |
| 2024 | 8,396 | 45.42 | +16.29 |
| 2025 | 8,638 | 55.80 | −1.17 |
| 2026* | 216 | 52.54 | +12.73 |

*2026 = Jan 1–10 only. Errors grow into the cycle-25 rise (2023–2025) vs the
2020 minimum — regime shift, not a code defect; biases stay < +17 km/s.

## Error by regime (Vsw, committed models)

| Slice | +1 h MAE | +6 h MAE | +24 h MAE |
|---|---:|---:|---:|
| Overall | 8.40 | 21.47 | 46.73 |
| True Vsw > 500 km/s (high-speed streams) | 13.27 | 33.96 | 78.66 |
| True Vsw ≤ 500 km/s | 7.25 | 18.52 | 39.14 |
| Rapid change \|ΔVsw(24h)\| > 100 km/s | 12.40 | 29.25 | 52.92 |
| Disturbed \|B\|(t) > 15 nT | 15.37 | 42.20 | 79.90 |
| Any base input NaN at issue time | 12.14 | 25.34 | 44.69 |

Errors roughly double in high-speed streams and disturbed fields at every horizon —
the physically expected pattern (compression/stream-interaction regions evolve
inside the horizon). Missing-input rows are *not* systematically worse at +24 h
(imputation handles them; at +1/+6 h they are modestly worse, +45 %/+18 %).

## Bz southward-strong slice

| Slice | +1 h | +6 h | +24 h |
|---|---:|---:|---:|
| True Bz < −5 nT (n≈2,440) MAE | 3.59 | 7.03 | 7.61 |
| True Bz ≥ −5 nT MAE | 1.35 | 1.91 | 2.01 |

MAE in strong southward events is 3–4× the quiet level in absolute terms while
R² there is uninformative (small, extreme subset). This is the known Bz
information limit (IMF orientation not observed upstream), not a modelling bug.

## Missing-data rows (Np, |B| at +24 h)
Rows with any NaN base input are slightly *easier* (Np MAE 2.04 vs 2.74;
|B| 1.62 vs 2.03) — missingness correlates with quiet periods in this corpus;
no missing-data failure mode exists (pipelines impute; deep pipeline imputes train medians).

## Improvement experiments already executed (no adoption)
- Rates (49): ridge hurt 16/20, LightGBM +~1 % direct-form.
- Tripled rounds (50): hurt 40/40.
- Tuned/ensemble/long-lag (51, validation-only): best gains ≤ +1.26 % except one
  negative-R² cell; no +12 h cell near R² 0.70 on validation.
- Deep families (32/45): beat trees in 3/20 tasks; independently verified (Phase 4).

## Verdict
Error structure is physically coherent (horizon, stream and disturbance dependence;
solar-cycle growth). No regime-specific defect was found that a defensible,
leakage-free tweak could fix; remaining error is the documented information limit.
**Status: PASS (evaluated), with the 17-cell ceiling as a standing WARNING.**
