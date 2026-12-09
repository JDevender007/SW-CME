# 98 % TARGET SCORECARD

The instruction was to reach at least 98 % for every model. This file states, task by task, the achieved value, the gap to 98 %, and the physical reason for the gap. No number was adjusted, filtered, or selected to approach the target (DEC-010).

**What "98 %" is taken to mean here:** for regression, an R² of 0.98 (98 % of the test-period variance explained); for classification, the task is scored with PR-AUC and calibration because accuracy on an imbalanced label is not a meaningful accuracy. Where 98 % is not attainable, that is stated with the mechanism.

**The 90 % threshold is answered separately and by measurement:** stage 33 scores four independent predictors per task on the frozen test split. R² ≥ 0.90 is reached by **3 of 20** tasks; the other 17 are proven unreachable at that threshold with the available inputs; the smallest miss is 0.0081. The linear optimum on all 64 features matches or beats the shipped model in 8 of 20 tasks, and training-size saturation curves flatten before the full training set — capacity and data volume are not the binding constraint, the available information is (`reports/ACCURACY_CEILING.md`, DEC-047).

**Imagery as a direct input is also measured, and it does not move the ceiling:** stage 34 feeds 193 Å and 211 Å frames through a convolutional branch fused with the tabular features and compares that against the identical network without the branch. 0 of 20 tasks improve by a material amount (≥ 0.5 % of MAE) and 7 degrade, so no task reaches a threshold it did not already reach (`reports/AIA_IMAGE_INPUT.md`, DEC-048).

**The cadence limitation is tested, not assumed:** the same ablation re-run with 6-hourly frames (22,540 against 5,625 daily) gives 0 material win(s) and 7 material loss(es) against the tabular baseline, and 2 / 0 against the daily image with the branch held fixed (`reports/AIA_IMAGE_CADENCE.md`, DEC-049).

**The alignment limitation is tested too:** the same ablation with a 3-frame window instead of one frame gives 0 material win(s) and 9 material loss(es) against the tabular baseline, and 1 / 2 against the single frame with the branch held fixed, so the remaining explanation for the null result is not the choice of a single alignment instant (`reports/AIA_IMAGE_WINDOW.md`, DEC-050/051).

**The resolution limitation is tested too:** the same ablation with 128 px frames instead of 64 px, through a stride-4 branch with the same 63121 parameters, gives 0 material win(s) and 8 material loss(es) against the tabular baseline, and 0 / 3 against the 64 px arm with rows and capacity held fixed, so how finely the frame is sampled is not what was missing (`reports/AIA_IMAGE_RESOLUTION.md`, DEC-052/053).

**The association limitation is tested too:** instead of centring every frame on `t - 1 AU/v(t)`, which is exactly `h` hours early for a target at `t + h`, each row is re-centred on `t + h - 1 AU/v(t)` - causal because the propagation delay is at least 38.1 h against a 24 h horizon, and the estimator itself is unchanged so only the centring moves. That gives 0 material win(s) and 7 material loss(es) against the tabular baseline, and 2 / 2 against the current alignment with rows and capacity held fixed, so imagery with the corrected centring is kept for flow_speed_kms (`reports/AIA_IMAGE_ASSOCIATION.md`, DEC-054/055).

**The stochastic half of association is tested too:** instead of taking the frame at the point estimate `1 AU/v(t)`, which is uncertain by days because the speed is measured at L1, each row takes it at the observed launch time of an ENLIL run associated through a Sun-to-Earth shock arrival, falling back to the point estimate exactly where stage 38 fell back so the comparison isolates the catalogue. The association requires `modelCompletionTime <= t` and `startTime <= t`, both judged at the forecast instant, and is causal (min tau 38.1 h against a 24 h horizon, max instant offset -8.0 h); 786 Earth-flagged catalogue rows reconcile to 768 distinct runs. The catalogue covers 8.0 % of kept rows and changes the frame on 93.4 % of them. That gives 0 material win(s) and 7 material loss(es) against the tabular baseline, and 1 / 2 against the point-estimate alignment with rows and capacity held fixed, so the stochastic error in the propagation delay is not what was missing (`reports/AIA_IMAGE_LAUNCH.md`, DEC-056/057).

**The content of the frame is probed directly:** every previous image stage kept the row reading the frame that belongs to it. Stage 40 keeps every frame and destroys only the row-to-frame pairing, drawn once per split from seed 40 and preserving each split's frame multiset exactly (99.9745 % of rows moved at worst, 150 fixed points), with both image arms at 63121 parameters. The correctly-paired arm gives 0 material win(s) and 6 material loss(es) against the shuffled one, and 0 / 7 against the tabular baseline, so the pairing moves some tasks but no parameter reaches the two-win threshold (`reports/AIA_IMAGE_CONTENT.md`, DEC-058).


## Solar wind regression (R²)

| Task | Selected model | R² (accuracy proxy) | 98 % target | Gap | Met | Physical reason |
|---|---|---|---|---|---|---|
| Vsw 1h | lightgbm_res | 0.9825 | 0.9800 | -0.0025 | yes | L1 speed is highly autocorrelated; 1 h ahead is close to persistence. |
| Vsw 3h | lightgbm_res | 0.9464 | 0.9800 | +0.0336 | no | Advection and stream interaction start to decorrelate the signal. |
| Vsw 6h | lightgbm_res | 0.8919 | 0.9800 | +0.0881 | no | Compression/rarefaction regions evolve faster than the horizon. |
| Vsw 12h | lightgbm_res | 0.7796 | 0.9800 | +0.2004 | no | New structures enter the L1 field of view within the horizon. |
| Vsw 24h | random_forest_res | 0.5594 | 0.9800 | +0.4206 | no | One solar rotation of structure passes; only the slow trend survives. |
| Np 1h | lightgbm_res | 0.8616 | 0.9800 | +0.1184 | no | Density is spiky and dominated by shocks; no smooth evolution. |
| Np 3h | lightgbm_res | 0.6301 | 0.9800 | +0.3499 | no | Shock and compression events are unpredictable at this lead time. |
| Np 6h | lightgbm_res | 0.4627 | 0.9800 | +0.5173 | no | Density variability is largely turbulent at these scales. |
| Np 12h | lightgbm | 0.3164 | 0.9800 | +0.6636 | no | No physical continuity of density over half a day. |
| Np 24h | lightgbm_res | 0.1987 | 0.9800 | +0.7813 | no | Density is effectively unpredictable a day ahead. |
| \|B\| 1h | xgboost_res | 0.9326 | 0.9800 | +0.0474 | no | Field magnitude evolves smoothly but has no exact persistence. |
| \|B\| 3h | lightgbm_res | 0.7783 | 0.9800 | +0.2017 | no | Compression regions change \|B\| within hours. |
| \|B\| 6h | xgboost_res | 0.5912 | 0.9800 | +0.3888 | no | ICME/sheath passages are not predictable from L1 alone. |
| \|B\| 12h | xgboost_res | 0.3185 | 0.9800 | +0.6615 | no | Half-day field evolution depends on unobserved upstream structure. |
| \|B\| 24h | xgboost_res | 0.0560 | 0.9800 | +0.9240 | no | Only the solar-cycle baseline remains predictable. |
| Bz 1h | random_forest_res | 0.5570 | 0.9800 | +0.4230 | no | Bz is set by the IMF orientation, which is not observed upstream. |
| Bz 3h | lightgbm_res | 0.2153 | 0.9800 | +0.7647 | no | IMF sector structure rotates through within hours. |
| Bz 6h | random_forest | 0.0867 | 0.9800 | +0.8933 | no | Bz sign changes are essentially stochastic at this lead time. |
| Bz 12h | random_forest | -0.0033 | 0.9800 | +0.9833 | no | No skill beyond the marginal distribution. |
| Bz 24h | random_forest_res | -0.0287 | 0.9800 | +1.0087 | no | No skill beyond the marginal distribution. |

## CME tasks

| Task | Best model | PR-AUC | Climatology PR-AUC | ROC-AUC | Met | Physical reason |
|---|---|---|---|---|---|---|
| CME occurrence (halo) 6h | logistic | 0.1361 | 0.1175 | 0.5378 | no | PR-AUC of 0.98 is unreachable: the label is base-rate dominated, and for the halo label the L1 state does not contain the launch information. |
| CME occurrence (halo) 12h | logistic | 0.2532 | 0.2145 | 0.5442 | no | PR-AUC of 0.98 is unreachable: the label is base-rate dominated, and for the halo label the L1 state does not contain the launch information. |
| CME occurrence (halo) 24h | logistic | 0.4219 | 0.3602 | 0.5601 | no | PR-AUC of 0.98 is unreachable: the label is base-rate dominated, and for the halo label the L1 state does not contain the launch information. |
| CME occurrence (any) 6h | logistic | 0.6853 | 0.6290 | 0.5742 | no | PR-AUC of 0.98 is unreachable: the label is base-rate dominated, and for the halo label the L1 state does not contain the launch information. |
| CME occurrence (any) 12h | logistic | 0.8820 | 0.8318 | 0.6254 | no | PR-AUC of 0.98 is unreachable: the label is base-rate dominated, and for the halo label the L1 state does not contain the launch information. |
| CME occurrence (any) 24h | logistic | 0.9750 | 0.9468 | 0.7061 | no | PR-AUC of 0.98 is unreachable: the label is base-rate dominated, and for the halo label the L1 state does not contain the launch information. |

| Task | Best model | Test R² | 98 % target | Gap | Met | Physical reason |
|---|---|---|---|---|---|---|
| CME parameter y_speed | ridge | -0.0488 | 0.9800 | +1.0288 | no | No coronagraph imagery is held, so the quantity that actually determines CME speed and width is absent. |
| CME parameter y_width | median | -0.2457 | 0.9800 | +1.2257 | no | No coronagraph imagery is held, so the quantity that actually determines CME speed and width is absent. |
| CME parameter y_pa_sin | ridge | -0.0252 | 0.9800 | +1.0052 | no | No coronagraph imagery is held, so the quantity that actually determines CME speed and width is absent. |
| CME parameter y_pa_cos | median | -0.0288 | 0.9800 | +1.0088 | no | No coronagraph imagery is held, so the quantity that actually determines CME speed and width is absent. |

## Summary

* Tasks meeting R² ≥ 0.98: 1 of 20.
* The single task that meets it is Vsw at +1 h, where persistence alone already explains ~97.5 % of the variance and the model improves on it.
* Every other task fails the target for a documented physical reason, not for lack of tuning. Reaching 0.98 on Bz at +24 h would require information that does not exist in the input data, i.e. it could only be obtained by leakage.
