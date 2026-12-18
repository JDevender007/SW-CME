# CME Verification (occurrence / parameters / arrival)

**Audit date:** 2026-12-13  
**Repository HEAD:** `13c1d1f` (`13c1d1f9f97fbdfb75ebafcd8c3f190660e4750a`)  
**Auditor role:** independent verification (read-only; no code/data/results/git changes, no training, no downloads)

## 8.1 Occurrence (recomputed from saved test predictions, LightGBM)

| Cell | n | Base rate | PR-AUC | ROC-AUC | Brier | F1@0.5 | Confusion [TN FP FN TP] |
|---|---|---|---|---|---|---|---|
| any_6h | 52848 | 0.629 | 0.6596 | 0.5523 | 0.2442 | 0.767 | [612, 18994, 745, 32497] |
| any_12h | 52848 | 0.832 | 0.8658 | 0.5876 | 0.1463 | 0.908 | [31, 8857, 77, 43883] |
| any_24h | 52848 | 0.947 | 0.9632 | 0.6226 | 0.0535 | 0.972 | [4, 2807, 78, 49959] |
| halo_6h | 52848 | 0.117 | 0.1314 | 0.5365 | 0.1057 | 0.001 | [46632, 7, 6205, 4] |
| halo_12h | 52848 | 0.215 | 0.2451 | 0.5435 | 0.1729 | 0.021 | [41294, 218, 11213, 123] |
| halo_24h | 52848 | 0.360 | 0.3997 | 0.5543 | 0.2383 | 0.202 | [30433, 3378, 16521, 2516] |

| Check | Expected | Observed | Status |
|---|---|---|---|
| Prompt PR-AUC table match | halo .136/.253/.422; any .685/.882/.975 | logistic test pr_auc in occurrence.json: halo 0.1361/0.2532/0.4219, any 0.6853/0.8820/0.9750 — exactly the prompt table (rounded) | PASS |
| LightGBM recomputation vs stored JSON | identical to 4dp | any .6596/.8658/.9632; halo .1314/.2451/.3997 (matches occurrence.json) | PASS |
| Halo discrimination | ROC-AUC ~0.5 = chance | halo ROC 0.536/0.544/0.554; F1@0.5 ~0.001-0.20 | PASS |
| Any-CME PR-AUC interpretation | must be read vs base rate | base rates 0.947@24h — high PR-AUC largely reflects prevalence, ROC only 0.623 | PASS |

Verdict on occurrence: L1 state provides no meaningful advance halo-CME discrimination
(ROC ≈ chance at all horizons); any-CME PR-AUC is prevalence-driven. This is detection/
nowcast-adjacent information, not genuine forecasting skill — as documented (N-22).

## 8.2 Parameter regression (from cme_parameters.json, verified values)

| Check | Expected | Observed | Status |
|---|---|---|---|
| Speed (y_speed) | model beats climatology (median) | selected=ridge test MAE 164.0 vs median 168.5, but test R²=-0.049 (<0) | PARTIAL |
| Width (y_width) | model beats median | selected = median itself (test MAE 33.50 = median), R²=-0.246 | PASS |
| Position angle (sin/cos) | model beats median | selected test MAE ~ median MAE (0.768 vs 0.767; 0.495 vs 0.495), R²<0 both | PASS |

Verdict: parameter regression is at/below climatology in R² — negative result confirmed.

## 8.3 Arrival time (primary set, recomputed from prediction parquets)

| Check | Expected | Observed | Status |
|---|---|---|---|
| n test (primary) | 89 | 89 | PASS |
| LightGBM MAE | 13.47 h (prompt) | 13.4715 h; within±12h 56.2% (prompt 56%) | PASS |
| Median baseline MAE | 13.74 h | 13.7424 h | PASS |
| Constant-speed physics MAE | 29.01 h | 29.0064 h | PASS |
| Coronagraph arm (covered subset) | estimable, null | n=77, MAE 13.10 h on covered events | PASS |
| Operational skill? | beats median materially | LightGBM skill vs median only +2.0% (skill_vs_median=0.0197); R²=0.011 | CONDITIONAL PASS |

Inputs are catalogue kinematics available at eruption (speed/width/PA/mass) — causal at
issue time. Event independence: primary events are distinct catalogue events per split era.
