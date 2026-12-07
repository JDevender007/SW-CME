| Arm | Model | n test | PR-AUC | ROC-AUC | Brier | Base rate | Threshold | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| forecast | logistic | 9747 | 0.1018 | 0.5533 | 0.0849 | 0.0913 | 0.0323 | 0.2757 | 0.0994 | 0.8596 | 0.1781 |
| forecast | lightgbm | 9747 | 0.1087 | 0.5742 | 0.0867 | 0.0913 | 0.0298 | 0.5899 | 0.1117 | 0.5022 | 0.1828 |
| forecast | climatology (no skill) | 9747 | 0.0913 | 0.5000 | 0.0832 | 0.0913 | n/a | n/a | n/a | n/a | n/a |
| nowcast | logistic | 9747 | 0.4814 | 0.8442 | 0.0627 | 0.0913 | 0.2397 | 0.9194 | 0.5765 | 0.4404 | 0.4994 |
| nowcast | lightgbm | 9747 | 0.5040 | 0.8450 | 0.0651 | 0.0913 | 0.2652 | 0.9087 | 0.5000 | 0.5652 | 0.5306 |
| nowcast | climatology (no skill) | 9747 | 0.0913 | 0.5000 | 0.0832 | 0.0913 | n/a | n/a | n/a | n/a | n/a |

Confusion matrix on the test block at the validation-frozen threshold:

| Arm | Model | TP | FP | FN | TN |
|---|---|---|---|---|---|
| forecast | logistic | 765 | 6935 | 125 | 1922 |
| forecast | lightgbm | 447 | 3554 | 443 | 5303 |
| nowcast | logistic | 392 | 288 | 498 | 8569 |
| nowcast | lightgbm | 503 | 503 | 387 | 8354 |

Selection is by validation PR-AUC only and the threshold by validation F1, both frozen before the test block is scored (DEC-006, DEC-068); accuracy and the confusion matrix are reported for completeness and never select anything.

The nowcast arm adds the eruption-time speed, acceleration and mass but excludes angular width and position angle, because CDAW derives `is_halo` from apparent width and position angle — a model reading them would decode the label rather than predict it.

A climatological forecast (constant train base rate) scores PR-AUC equal to the test base rate by definition; a model at or below that line carries no usable signal.