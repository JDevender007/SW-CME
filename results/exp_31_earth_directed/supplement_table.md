### Classification accuracy and confusion matrix (stage 15, saved thresholds)

| Label | Window | Model | Threshold | Accuracy | Base rate | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|
| any | 6h | lightgbm | 0.3055 | 0.6286 | 0.6290 | 33189 | 19574 | 53 | 32 |
| any | 6h | logistic | 0.5758 | 0.6287 | 0.6290 | 33217 | 19596 | 25 | 10 |
| any | 12h | lightgbm | 0.3878 | 0.8316 | 0.8318 | 43938 | 8878 | 22 | 10 |
| any | 12h | logistic | 0.3295 | 0.8318 | 0.8318 | 43959 | 8888 | 1 | 0 |
| any | 24h | lightgbm | 0.5645 | 0.9450 | 0.9468 | 49937 | 2805 | 100 | 6 |
| any | 24h | logistic | 0.4218 | 0.9468 | 0.9468 | 50036 | 2811 | 1 | 0 |
| halo | 6h | lightgbm | 0.0410 | 0.2161 | 0.1175 | 5588 | 40807 | 621 | 5832 |
| halo | 6h | logistic | 0.0712 | 0.1346 | 0.1175 | 6056 | 45580 | 153 | 1059 |
| halo | 12h | lightgbm | 0.1015 | 0.3312 | 0.2145 | 9650 | 33657 | 1686 | 7855 |
| halo | 12h | logistic | 0.1769 | 0.3050 | 0.2145 | 9736 | 35127 | 1600 | 6385 |
| halo | 24h | lightgbm | 0.2266 | 0.4577 | 0.3602 | 15324 | 24949 | 3713 | 8862 |
| halo | 24h | logistic | 0.4238 | 0.6346 | 0.3602 | 3124 | 3399 | 15913 | 30412 |

Accuracy is shown next to PR-AUC, never instead of it: with base rates from 0.117 to 0.947 an always-yes classifier scores high while carrying no information.

### CME parameter regression: median absolute error (stage 16, saved predictions)

| Target | Model | MedAE | MAE | n |
|---|---|---|---|---|
| y_pa_cos | lightgbm | 0.4646 | 0.5022 | 9,747 |
| y_pa_sin | lightgbm | 0.8187 | 0.7712 | 9,747 |
| y_speed | lightgbm | 127.6617 | 167.3223 | 9,747 |
| y_width | lightgbm | 25.4286 | 33.8396 | 9,747 |
| y_pa_cos | median | 0.4605 | 0.4952 | 9,747 |
| y_pa_sin | median | 0.8829 | 0.7671 | 9,747 |
| y_speed | median | 116.0000 | 168.5434 | 9,747 |
| y_width | median | 19.0000 | 33.5016 | 9,747 |
| y_pa_cos | ridge | 0.4612 | 0.4942 | 9,747 |
| y_pa_sin | ridge | 0.8640 | 0.7677 | 9,747 |
| y_speed | ridge | 122.6084 | 163.9855 | 9,747 |
| y_width | ridge | 23.0983 | 32.3437 | 9,747 |

Median absolute error is robust to the occasional very large miss that inflates MAE; both are computed from the predictions on disk, so no model was re-fitted to produce this table.