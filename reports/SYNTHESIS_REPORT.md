# ISW-CME v2 -- Synthesis Report

_Generated 2026-12-07T11:40:08Z by `scripts/make_synthesis_report.py` from the committed artefacts under `results/` and `docs/`. Every number below is read from an artefact at generation time; none is typed in. Evidence labels (`[VERIFIED-RESULT]`, `[VERIFIED-DATA]`, `[VERIFIED-MODEL]`, `[VERIFIED-CODE]`, `[LITERATURE]`, `[INFERRED]`, `[ASSUMED]`, `[NOT-AVAILABLE]`) mark how each statement is supported._

This is the cross-document view. `RESEARCH_REPORT.md` carries the task-by-task status, `PROJECT_COMPLETION_REPORT.md` the stage-30 attestation, `TARGET_98_SCORECARD.md` the 98 % scorecard and `ACCURACY_CEILING.md` the ceiling study; this report joins them into one arc and does not restate them.

## 1. The question and the verdict

Can hourly solar-wind and CME inputs forecast four parameters -- `flow_speed_kms`, `proton_density_cm3`, `b_field_mag_avg_nt`, `bz_gsm_nt` -- at horizons 1/3/6/12/24 h at R² ≥ 0.90, and does adding SDO/AIA imagery raise it? **Answer: partly, and imagery does not.** 3 of 20 parameter x horizon tasks reach R² ≥ 0.90 on the committed model; 17 are `UNREACHABLE` by the ceiling's own bounds -- the smallest gap is 0.0081 (task `flow_speed_kms_6h`) -- so the shortfall is a property of the target, not of model capacity. `[VERIFIED-RESULT]` (`results/exp_20_ceiling/ceiling.csv`)

The imagery half of the question was tested directly and rejected on evidence: across every AIA probe the image input never produced a significant, material win that survived. `[VERIFIED-RESULT]` (`results/exp_07_aia_gate/aia_gate.json`, `results/exp_2*_aia_*/aia_*.json`)

## 2. Data

OMNI hourly, 2010-01-01 to 2026-01-10, 64 features after excluding the geomagnetic indices (`kp_index, kp_times_10, dst_index_nt, ap_index_nt, ae_index_nt`) because they are downstream of the target. Chronological split, no shuffle: train 61,368 (2010-01-01..2016-12-31), val 26,280 (2017-01-01..2019-12-31), test 52,848 (2020-01-01..2026-01-10). Leakage gate: 12 checks, 0 failed. `[VERIFIED-DATA]` (`results/exp_01_dataset/summary.json`, `leakage_checks_stage12.json`)

Imagery input: daily SDO/AIA synoptic FITS at 193 A and 211 A only (`[VERIFIED-CODE]` -- `vssc_sw.data.aia._discover()` rglobs only the `aia_193`/`aia_211` roots, so the tabular feature path cannot see the other five channels; stage 43's pre-registered wavelength probe (DEC-066) is their only reader); acquisition of all five was directed on 2026-12-06 (DEC-064) and halted on 2026-12-07 (DEC-065), which keeps training on 193/211 and gates any further acquisition on a measured accuracy gain: `download_manifest_channels.csv` holds 28,560 rows, 28,319 verified at generation time (acquisition resumed and completed 2026-12-07 per DEC-066; the download script is resumable). `[VERIFIED-DATA]` (`docs/DECISION_LOG.md` DEC-064, DEC-065, DEC-066)

## 3. Methods, in one paragraph

LightGBM residual models selected on validation MAE only, with persistence / recurrence-27 d / climatology baselines, bootstrap CIs, multi-seed robustness, feature-family ablation, selection-sensitivity sweeps, conformal intervals, CME-aware and extreme-event variants, a deep (LSTM/transformer) arm, and a CDAW/DONKI cross-check. Test split is read once, at the end. `[VERIFIED-CODE]` (`scripts/run_all_v2.py`, 33 stages; `docs/DECISION_LOG.md` 67 pre-registrations)

## 4. Results -- the 20 tasks

| param | h | selected model | test MAE | R² (committed) | verdict | headroom to 0.90 |
|---|---|---|---|---|---|---|
| b_field_mag_avg_nt | 1 | xgboost_res | 0.480 | 0.9326 | REACHABLE | -0.0326 |
| b_field_mag_avg_nt | 3 | lightgbm_res | 0.884 | 0.7783 | UNREACHABLE | 0.1172 |
| b_field_mag_avg_nt | 6 | xgboost_res | 1.226 | 0.5912 | UNREACHABLE | 0.2950 |
| b_field_mag_avg_nt | 12 | xgboost_res | 1.644 | 0.3185 | UNREACHABLE | 0.5589 |
| b_field_mag_avg_nt | 24 | xgboost_res | 2.018 | 0.0560 | UNREACHABLE | 0.7908 |
| bz_gsm_nt | 1 | random_forest_res | 1.456 | 0.5570 | UNREACHABLE | 0.3430 |
| bz_gsm_nt | 3 | lightgbm_res | 1.981 | 0.2153 | UNREACHABLE | 0.6847 |
| bz_gsm_nt | 6 | random_forest | 2.145 | 0.0867 | UNREACHABLE | 0.8133 |
| bz_gsm_nt | 12 | random_forest | 2.241 | -0.0033 | UNREACHABLE | 0.9033 |
| bz_gsm_nt | 24 | random_forest_res | 2.271 | -0.0287 | UNREACHABLE | 0.9061 |
| flow_speed_kms | 1 | lightgbm_res | 8.401 | 0.9825 | REACHABLE | -0.0825 |
| flow_speed_kms | 3 | lightgbm_res | 14.892 | 0.9464 | REACHABLE | -0.0465 |
| flow_speed_kms | 6 | lightgbm_res | 21.473 | 0.8919 | UNREACHABLE | 0.0081 |
| flow_speed_kms | 12 | lightgbm_res | 31.613 | 0.7796 | UNREACHABLE | 0.1204 |
| flow_speed_kms | 24 | random_forest_res | 46.727 | 0.5594 | UNREACHABLE | 0.3284 |
| proton_density_cm3 | 1 | lightgbm_res | 0.860 | 0.8616 | UNREACHABLE | 0.0384 |
| proton_density_cm3 | 3 | lightgbm_res | 1.554 | 0.6301 | UNREACHABLE | 0.2699 |
| proton_density_cm3 | 6 | lightgbm_res | 2.015 | 0.4627 | UNREACHABLE | 0.4373 |
| proton_density_cm3 | 12 | lightgbm | 2.449 | 0.3164 | UNREACHABLE | 0.5836 |
| proton_density_cm3 | 24 | lightgbm_res | 2.721 | 0.1987 | UNREACHABLE | 0.7013 |

`[VERIFIED-RESULT]` (`results/exp_20_ceiling/ceiling.csv`, `results/exp_03_trees/selected_models.csv`). 3 tasks at or above 0.90, 3 `REACHABLE` / 17 `UNREACHABLE`.

## 5. What the imagery probes found

11 image-experiment result files across 11 experiments (07 aia gate, 21 aia image, 22 aia cadence, 23 aia window, 24 aia resolution, 25 aia association, 26 aia launch, 27 aia content, 28 aia capacity, 29 aia fov, 30 aia channels). Verdict cells tally to: `keep_image_input` 11, `mixed` 10, `no_significant_gain` 8, `reject_image_input` 35. `[VERIFIED-RESULT]` (`results/exp_2*_aia_*/aia_*.json`)

The gate that decided whether to keep the image input returned `keep_daily_cadence` -- absolute AIA wins 0, losses 4 across 4 horizons, so daily cadence was kept and the 6 h upgrade was not justified (`download_6h_justified=false`). `[VERIFIED-RESULT]` (`results/exp_07_aia_gate/aia_gate.json`)

Deep arm: 152 fits over 20 tasks; deep beat the tree on 3 and the multimodal variant was better on 0. `[VERIFIED-RESULT]` (`results/exp_19_deep/deep_summary.json`)

## 6. Robustness and verification

Feature families: removing `instantaneous, lag, rolling, calendar` was ablated. Families that carried skill (significant in every seed, positive dMAE): `instantaneous` (h 1,3,6,12,24); families whose removal significantly *helped*: none. `[VERIFIED-RESULT]` (`results/exp_15_feature_ablation/feature_ablation.json`, statistic: dMAE = MAE(without family) - MAE(all), paired per split)

Arrival task (label set `primary`, n train/val/test 79/9/89, reference `tau = 1 AU / v_linear`): LightGBM test MAE 13.471, R² 0.0106, skill vs the physics reference 0.5356 and vs the median 0.0197 (no model was selected -- DEC-027 reports all four a-priori forms). `[VERIFIED-RESULT]` (`results/exp_10_cme_arrival/arrival.json`)

Occurrence (halo, 6 h): LightGBM PR-AUC 0.1314 against a base rate of 0.1175 -- lift, not skill. `[VERIFIED-RESULT]` (`results/exp_04_cme_occurrence/occurrence.json`)

CME parameters (4 tasks): y_speed [ridge] R² -0.049; y_width [median] R² -0.246; y_pa_sin [ridge] R² -0.025; y_pa_cos [median] R² -0.029. `[VERIFIED-RESULT]` (`results/exp_05_cme_parameters/cme_parameters.json`)

Conformal intervals: 20 tasks carry a nominal 90 % interval; mean empirical coverage 0.8591. `[VERIFIED-RESULT]` (`results/exp_06_uncertainty/conformal.json`)

CDAW/DONKI cross-check: 8,129 events matched of 24,191 CDAW and 9,003 DONKI (Jaccard 0.324; CDAW-only 16,062, DONKI-only 874). `[VERIFIED-RESULT]` (`results/exp_18_cdaw_donki/crosscheck.json`). Figures registered: 20 (`results/exp_09_figures/figure_index.json`).

## 7. What is verified, and what is open

Ledger: 131 claims; decisions: 67 pre-registrations (DEC-001..DEC-067); completion: verdict `PASS`, 22/22 checks, 5 documented gaps. `[VERIFIED-RESULT]` (`docs/CLAIM_LEDGER.md`, `docs/DECISION_LOG.md`, `results/exp_17_completion/completion.json`)

**Open items.** (1) Wavelength question: training uses 193/211 A only and the five additional channels sit in isolated `raw/SWP_<ch>` trees with their own manifest; DEC-065 gates any training use of another channel on a measured accuracy gain, and that measurement is the stage-43 probe (DEC-066, three arms on one seven-channel cache), run on 2026-12-07; its adoption verdict is recorded in `reports/AIA_CHANNELS.md`. (2) The 17 `UNREACHABLE` tasks are bounded by the target's own noise floor -- no model change can close them. (3) The 6 h imagery upgrade stayed unjustified by the gate and was not pursued.

_End of synthesis. Regenerate with `python scripts/make_synthesis_report.py`._
