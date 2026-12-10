# Phase 9 — CME Final Evaluation (2026-12-09)

All metrics below recomputed independently from saved test predictions
(read-only probe) unless marked artefact-only. Test = frozen split throughout.

## A. CME occurrence (halo / any × 6/12/24 h)

| Label | Window | Form | PR-AUC | ROC-AUC | Brier | Base rate | P@0.5 | R@0.5 | F1@0.5 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| halo | 6h | logistic | 0.1361 | 0.5378 | 0.1036 | 0.1175 | 0.333 | 0.000 | 0.000 |
| halo | 6h | lightgbm | 0.1314 | 0.5365 | 0.1057 | 0.1175 | 0.364 | 0.001 | 0.001 |
| halo | 12h | logistic | 0.2532 | 0.5442 | 0.1678 | 0.2145 | 0.529 | 0.001 | 0.002 |
| halo | 12h | lightgbm | 0.2451 | 0.5435 | 0.1729 | 0.2145 | 0.361 | 0.011 | 0.021 |
| halo | 24h | logistic | 0.4219 | 0.5601 | 0.2280 | 0.3602 | 0.558 | 0.024 | 0.046 |
| halo | 24h | lightgbm | 0.3997 | 0.5543 | 0.2383 | 0.3602 | 0.427 | 0.132 | 0.202 |
| any | 6h | logistic | 0.6853 | 0.5742 | 0.2403 | 0.6290 | 0.629 | 1.000 | 0.772 |
| any | 6h | lightgbm | 0.6596 | 0.5523 | 0.2442 | 0.6290 | 0.631 | 0.978 | 0.767 |
| any | 12h | logistic | 0.8820 | 0.6254 | 0.1430 | 0.8318 | 0.832 | 1.000 | 0.908 |
| any | 12h | lightgbm | 0.8658 | 0.5876 | 0.1463 | 0.8318 | 0.832 | 0.998 | 0.908 |
| any | 24h | logistic | 0.9750 | 0.7061 | 0.0506 | 0.9468 | 0.947 | 1.000 | 0.973 |
| any | 24h | lightgbm | 0.9632 | 0.6226 | 0.0535 | 0.9468 | 0.947 | 0.998 | 0.972 |

Notes: (1) Halo probabilities rarely reach 0.5 (logistic recall@0.5 ≈ 0) — threshold-free
metrics (PR/ROC/Brier) are primary; accuracy at validation-Frozen thresholds is reported
in the supplement artefact (halo accuracy 0.135–0.635, tuned for F1 not accuracy).
(2) The `any` label's high PR-AUCs track its 0.63–0.95 base rates (ROC 0.55–0.71 is the
honest skill reading). (3) All ROC-AUCs 0.54–0.71: near-chance from L1 state, consistent
with the causal argument (launch precedes any L1 signature). Negative sampling =
no catalogue event inside the window; class imbalance handled by PR-AUC/Brier reporting.

## B. CME parameters (speed / width / position angle), n=9,747 test
Selected-form test R²: speed −0.049 (MAE 164.0 km/s), width −0.246 (33.5°),
PA-sin −0.025, PA-cos −0.029 — all worse than climatology (median baseline wins
width/PA-cos). No source-location label exists in the frozen catalogue extract
(CDAW source longitude/latitude not carried into `cme_catalog.parquet`) → source
location NOT TESTED (no labels), correctly absent rather than invented.

## C. Earth-directed classification (Task C) — forecast vs nowcast kept separate
- Forecast arm (pre-eruption quantities only): LightGBM PR-AUC **0.1087** vs base 0.0913.
- Nowcast arm (eruption-time catalogue quantities): PR-AUC **0.5040**.
(Artefact `exp_31_earth_directed`, claims C-222/C-223; not recomputed in this phase.)

## D. Arrival time (89 primary test events; documented associations only)
| Arm | MAE (h) | RMSE (h) | R² | ±6 h | ±12 h | ±24 h |
|---|---:|---:|---:|---:|---:|---:|
| Train median | 13.74 | 17.77 | −0.066 | 31.5 % | 55.1 % | 80.9 % |
| Physics (1 AU / v_lin) | 29.01 | 41.24 | −4.745 | 14.6 % | 34.8 % | 53.9 % |
| Ridge | 14.92 | 19.30 | −0.258 | 25.8 % | 52.8 % | 79.8 % |
| LightGBM | 13.47 | 17.12 | +0.011 | 24.7 % | 56.2 % | 85.4 % |

Drag-based model: **NOT IMPLEMENTED** — a defensible drag run needs a validated drag
coefficient and ambient-wind profile inputs that the frozen catalogue extract does not
carry with provenance; inventing γ would be fabrication-by-assumption. The constant-speed
physics arm above is the honest propagation baseline and it fails badly (see stage 48
acceleration analysis for the same failure mode).

## E. Geomagnetic disturbance expectation
Stage 48 (DEC-076): P(dst_min ≤ −50 nT | documented Earth-associated CME) —
logistic PR-AUC 0.5551 vs base 0.5227, ROC-AUC 0.493, Brier 0.363 vs 0.255 climatology;
LightGBM ROC-AUC 0.451. **Not skilful.** The conditioning caveat is structural and is
carried in every artefact: membership in the matched table implies Earth arrival, so
this is never P(storm | any CME). No causal claim is made.

## Verdict
All CME tasks are implemented and evaluated with honest negatives preserved:
**PASS (evaluated)** for the pipeline; scientific skill is near-chance to weak
by measurement, which is the finding — not a defect to be tuned away on test data.
