## CNN-LSTM in the deep comparison (stage 45, DEC-069)

Artefact: `results/exp_32_cnn_lstm/cnn_lstm.json`. The comparison is the stage-32 grid re-run with `ARCHS` extended to five families. The grid holds 177 fits, 25 of them CNN-LSTM: a cold run trains the candidates that are missing and a warm run re-reads every fit from cache, so the numbers below do not depend on which. Selection is unchanged: validation MAE, test scored once per fit and never used to choose anything.

### Base arm (20 tasks, seed 42)

| Task | Selected (5 archs) | Selected (4 archs, counterfactual) | Changed | CNN-LSTM val MAE | Rank | CNN-LSTM test MAE |
|---|---|---|---|---|---|---|
| b_field_mag_avg_nt_12h | transformer | transformer | no | 1.4519 | 4/5 | 1.6275 |
| b_field_mag_avg_nt_1h | gru | gru | no | 0.4808 | 4/5 | 0.5150 |
| b_field_mag_avg_nt_24h | gru | gru | no | 1.6993 | 4/5 | 1.9757 |
| b_field_mag_avg_nt_3h | gru | gru | no | 0.8229 | 3/5 | 0.9979 |
| b_field_mag_avg_nt_6h | transformer | transformer | no | 1.1010 | 2/5 | 1.2557 |
| bz_gsm_nt_12h | transformer | transformer | no | 1.5541 | 5/5 | 2.2479 |
| bz_gsm_nt_1h | gru | gru | no | 1.1386 | 5/5 | 1.4640 |
| bz_gsm_nt_24h | transformer | transformer | no | 1.5481 | 2/5 | 2.2476 |
| bz_gsm_nt_3h | transformer | transformer | no | 1.4489 | 2/5 | 1.9738 |
| bz_gsm_nt_6h | transformer | transformer | no | 1.5240 | 2/5 | 2.1788 |
| flow_speed_kms_12h | gru | gru | no | 28.3988 | 4/5 | 32.4210 |
| flow_speed_kms_1h | gru | gru | no | 7.3488 | 3/5 | 9.3864 |
| flow_speed_kms_24h | transformer | transformer | no | 45.4232 | 5/5 | 47.9017 |
| flow_speed_kms_3h | transformer | transformer | no | 13.4854 | 3/5 | 16.8295 |
| flow_speed_kms_6h | transformer | transformer | no | 19.4157 | 4/5 | 23.0243 |
| proton_density_cm3_12h | transformer | transformer | no | 2.3477 | 3/5 | 2.4303 |
| proton_density_cm3_1h | lstm | lstm | no | 0.8618 | 4/5 | 0.9138 |
| proton_density_cm3_24h | transformer | transformer | no | 2.5353 | 4/5 | 2.6570 |
| proton_density_cm3_3h | gru | gru | no | 1.5452 | 4/5 | 1.5847 |
| proton_density_cm3_6h | transformer | transformer | no | 1.9423 | 3/5 | 2.0076 |

CNN-LSTM is selected in 0 of 20 base tasks; adding it would have changed the selection in 0 of them against the four-arch counterfactual.

### Multimodal arm (5 Vsw horizons, seed 42)

| Task | Selected (5 archs) | Selected (4 archs, counterfactual) | Changed | CNN-LSTM val MAE | Rank | CNN-LSTM test MAE |
|---|---|---|---|---|---|---|
| 12h | transformer | transformer | no | 29.3288 | 4/5 | 33.8383 |
| 1h | gru | gru | no | 7.6107 | 4/5 | 9.7433 |
| 24h | transformer | transformer | no | 45.3233 | 4/5 | 51.5789 |
| 3h | transformer | transformer | no | 13.8922 | 2/5 | 17.9284 |
| 6h | transformer | transformer | no | 20.3310 | 4/5 | 25.0646 |

CNN-LSTM is selected in 0 of 5 multimodal horizons; selections changed in 0.

The counterfactual column is validation-only by construction: it is what the selection would have been with four candidates, computed from the same fit records. Test metrics appear only as recorded per fit, and the authoritative deep-versus-tree claim is the one stage 32 recomputed under the five-architecture selection (`results/exp_19_deep/deep_summary.json`).
