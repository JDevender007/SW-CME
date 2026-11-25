| Label | Window | Model | PR-AUC | ROC-AUC | Brier | Base rate | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| halo | 6h | lightgbm | 0.1314 | 0.5365 | 0.1057 | 0.1175 | 0.1204 | 0.9000 | 0.2125 |
| halo | 6h | logistic | 0.1361 | 0.5378 | 0.1036 | 0.1175 | 0.1173 | 0.9754 | 0.2094 |
| halo | 6h | climatology (no skill) | 0.1175 | n/a | 0.1037 | 0.1175 | n/a | n/a | n/a |
| halo | 12h | lightgbm | 0.2451 | 0.5435 | 0.1729 | 0.2145 | 0.2228 | 0.8513 | 0.3532 |
| halo | 12h | logistic | 0.2532 | 0.5442 | 0.1678 | 0.2145 | 0.2170 | 0.8589 | 0.3465 |
| halo | 12h | climatology (no skill) | 0.2145 | n/a | 0.1685 | 0.2145 | n/a | n/a | n/a |
| halo | 24h | lightgbm | 0.3997 | 0.5543 | 0.2383 | 0.3602 | 0.3805 | 0.8050 | 0.5167 |
| halo | 24h | logistic | 0.4219 | 0.5601 | 0.2280 | 0.3602 | 0.4789 | 0.1641 | 0.2444 |
| halo | 24h | climatology (no skill) | 0.3602 | n/a | 0.2305 | 0.3602 | n/a | n/a | n/a |
| any | 6h | lightgbm | 0.6596 | 0.5523 | 0.2442 | 0.6290 | 0.6290 | 0.9984 | 0.7718 |
| any | 6h | logistic | 0.6853 | 0.5742 | 0.2403 | 0.6290 | 0.6290 | 0.9992 | 0.7720 |
| any | 6h | climatology (no skill) | 0.6290 | n/a | 0.2431 | 0.6290 | n/a | n/a | n/a |
| any | 12h | lightgbm | 0.8658 | 0.5876 | 0.1463 | 0.8318 | 0.8319 | 0.9995 | 0.9080 |
| any | 12h | logistic | 0.8820 | 0.6254 | 0.1430 | 0.8318 | 0.8318 | 1.0000 | 0.9082 |
| any | 12h | climatology (no skill) | 0.8318 | n/a | 0.1452 | 0.8318 | n/a | n/a | n/a |
| any | 24h | lightgbm | 0.9632 | 0.6226 | 0.0535 | 0.9468 | 0.9468 | 0.9980 | 0.9717 |
| any | 24h | logistic | 0.9750 | 0.7061 | 0.0506 | 0.9468 | 0.9468 | 1.0000 | 0.9727 |
| any | 24h | climatology (no skill) | 0.9468 | n/a | 0.0516 | 0.9468 | n/a | n/a | n/a |

A climatological forecast (constant train base rate) has PR-AUC equal to the base rate by definition; any model at or below that line carries no usable signal. The F1-maximising threshold degenerates to "predict positive everywhere" when the base rate is very high, which is exactly why accuracy is not used here.

`halo` counts only halo CMEs (the Earth-directed candidates, ~12% of the catalogue). `any` counts every catalogued CME and is a diagnostic: with several CMEs detected per day the label is dominated by the base rate and cannot be forecast from L1 state.