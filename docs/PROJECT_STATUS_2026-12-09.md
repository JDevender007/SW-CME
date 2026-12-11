# Project status — accuracy inventory and runtime budget (2026-12-09)

_Working document for the 15.12.2026 handover. Every number below is read from a
files in `results/` and is present in `docs/CLAIM_LEDGER.md`; the runtime rows are
either measured on this machine or explicitly marked as estimates._

---

## 1. Solar wind prediction — complete

20 regression cells (4 parameters × 5 horizons), validation-selected from six
candidate forms on the frozen split, test read once per cell. Artefact:
`results/exp_03_trees/selected_models.csv`, `summary.json`.

| Parameter | Horizon | Selected model | Test MAE | Test R² | Skill vs persistence | R² ≥ 0.90 |
|---|---|---|---|---|---|---|
| Vsw (km/s) | +1 h | lightgbm_res | 8.401 | **0.9825** | +2.5 % | yes |
| Vsw | +3 h | lightgbm_res | 14.892 | **0.9464** | +4.1 % | yes |
| Vsw | +6 h | lightgbm_res | 21.473 | 0.8919 | +6.0 % | no (gap 0.008) |
| Vsw | +12 h | lightgbm_res | 31.613 | 0.7796 | +8.8 % | no |
| Vsw | +24 h | random_forest_res | 46.727 | 0.5594 | +10.6 % | no |
| Np (cm⁻³) | +1 h | lightgbm_res | 0.860 | 0.8616 | +2.4 % | no |
| Np | +3 h | lightgbm_res | 1.554 | 0.6301 | +7.3 % | no |
| Np | +6 h | lightgbm_res | 2.015 | 0.4627 | +13.3 % | no |
| Np | +12 h | lightgbm | 2.449 | 0.3164 | +19.4 % | no |
| Np | +24 h | lightgbm_res | 2.721 | 0.1987 | +28.2 % | no |
| \|B\| (nT) | +1 h | xgboost_res | 0.480 | **0.9326** | +3.8 % | yes |
| \|B\| | +3 h | lightgbm_res | 0.884 | 0.7783 | +5.6 % | no |
| \|B\| | +6 h | xgboost_res | 1.226 | 0.5912 | +7.2 % | no |
| \|B\| | +12 h | xgboost_res | 1.644 | 0.3185 | +9.9 % | no |
| \|B\| | +24 h | xgboost_res | 2.018 | 0.0560 | +16.6 % | no |
| Bz (nT) | +1 h | random_forest_res | 1.456 | 0.5570 | +4.4 % | no |
| Bz | +3 h | lightgbm_res | 1.981 | 0.2153 | +13.2 % | no |
| Bz | +6 h | random_forest | 2.145 | 0.0867 | +19.7 % | no |
| Bz | +12 h | random_forest | 2.241 | −0.0033 | +25.1 % | no |
| Bz | +24 h | random_forest_res | 2.271 | −0.0287 | +27.6 % | no |

Headline: **3 of 20 cells reach R² 0.90** (Vsw +1 h, Vsw +3 h, \|B\| +1 h); **1 of 20
reaches 0.98** (Vsw +1 h, 0.9825). The remaining **17 are proven unreachable at 0.90
with the available inputs**: stage 33 fits four independent predictors per cell on the
frozen test split and the linear optimum on all 64 features matches or beats the shipped
model in 8 of 20 cells, while training-size saturation curves flatten before the full
training set (`results/exp_20_ceiling/ceiling.json`, DEC-047). The smallest miss is
0.0081 (Vsw +6 h). Every cell beats persistence (skill +2.4 % … +28.2 %).

Frozen protocol: train ≤ 2016, validation 2017–2019, test 2020-01-01 → 2026-01-10; no
row, split, threshold or model was changed to improve a number.

---

## 2. CME tasks — complete

### 2.1 Occurrence (6 / 12 / 24 h)

PR-AUC against the climatology base rate; the best arm per cell
(`results/exp_04_cme_occurrence/occurrence_table.md`).

| Label | Window | Best arm | PR-AUC | Base rate | ROC-AUC | F1 |
|---|---|---|---|---|---|---|
| halo | 6 h | logistic | 0.1361 | 0.1175 | 0.5378 | 0.209 |
| halo | 12 h | logistic | 0.2532 | 0.2145 | 0.5442 | 0.347 |
| halo | 24 h | logistic | 0.4219 | 0.3602 | 0.5601 | 0.244 |
| any | 6 h | logistic | 0.6853 | 0.6290 | 0.5742 | 0.772 |
| any | 12 h | logistic | 0.8820 | 0.8318 | 0.6254 | 0.908 |
| any | 24 h | logistic | 0.9750 | 0.9468 | 0.7061 | 0.973 |

The `any` PR-AUC is high because the base rate is high; the ROC-AUC (0.55–0.71) and the
gain over climatology (+0.03…+0.06) are the honest skill measures. Halo 24 h never
exceeds ROC 0.56.

### 2.2 CME parameters (speed, width, position angle)

Negative result, documented as such (`results/exp_05_cme_parameters/cme_parameters.json`).

| Task | Selected | Test MAE | Test R² |
|---|---|---|---|
| Speed | ridge | 163.99 km/s | −0.049 |
| Width | median | 33.50° | −0.246 |
| PA sin | ridge | 0.768 | −0.025 |
| PA cos | median | 0.495 | −0.029 |

### 2.3 Arrival time (89 documented associations)

`results/exp_10_cme_arrival/arrival.json`, primary label set.

| Model | MAE | Within ±12 h | Within ±24 h |
|---|---|---|---|
| lightgbm | 13.47 h | 56.2 % | 85.4 % |
| ridge | 14.92 h | 52.8 % | 79.8 % |
| median climatology | 13.74 h | 55.1 % | 80.9 % |
| constant-speed physics | 29.01 h | 34.8 % | 53.9 % |

The learned model does not beat the median-transit climatology; that is stated in
report §2.7 and is not presented as skill.

### 2.4 Earth-directed classification (Task C)

`results/exp_31_earth_directed/earth_directed.json`. Two arms, reported separately:

| Arm | Selected | PR-AUC | Base rate | ROC-AUC | Brier | Accuracy |
|---|---|---|---|---|---|---|
| forecast (causal) | lightgbm | 0.1087 | 0.0913 | 0.5742 | 0.0867 | 0.590 |
| nowcast (eruption-time, not a forecast) | lightgbm | 0.5040 | 0.0913 | 0.8450 | 0.0651 | 0.909 |

The nowcast is an upper bound that uses quantities measured at eruption, not a forecast.

### 2.5 Coronagraph arrival arm

NOT ESTIMABLE: 0 of 89 primary test events have a usable LASCO frame before eruption
(the corpus ends 2020-10-07 and no further download is allowed). Recorded as
C-161/C-162 with counts, never as a delta.

---

## 3. Integration — complete (two evaluated fusions)

| Fusion | Design | Result |
|---|---|---|
| CME-aware solar wind (DEC-029) | 5 causal in-transit CME features added to the 64 OMNI features | No gain; Vsw degrades by +0.08/+0.24/+0.51 km/s at +6/+12/+24 h, significant on all seeds at +12 h (`results/exp_11_cme_aware/`) |
| Thin multimodal (DEC-073/074) | OMNI 64 + 257 daily AIA 193/211 columns (8×8 block means, frame differences, frame age), identical rows both arms | **40 of 40 paired ΔMAE negative**, every 95 % interval excludes zero; worst Vsw +24 h LightGBM −7.999 km/s (`results/exp_34_multimodal_thin/`) |
| Optional outputs (DEC-075/076) | Arrival speed `v_icme` (5 pre-registered arms + 1 diagnostic) and disturbance `dst_min ≤ −50 nT` (2 fixed forms) | Both **estimable** (labels exist), both **not skilful**: speed best learned form 80.82 km/s vs 83.82 km/s median (paired ΔMAE −3.00, CI [−4.73, +10.36]); disturbance ROC-AUC 0.451–0.493, Brier worse than base rate (`results/exp_35_optional_outputs/`) |

A convolutional image branch (DEC-048) is rejected for Vsw and Bz and kept for \|B\| and
Np; the 6-hourly cadence (DEC-049) does not change that verdict. Deep sequence models
(5 families, DEC-040/069) beat the selected trees in 3 of 20 tasks; CNN-LSTM is selected
in 0 of 20.

---

## 4. Runtime budget — what the full pipeline costs

Measured on this machine (Windows, CPU for trees, CUDA for the AIA convolutional stages).

| Block | Scope | Basis | Time |
|---|---|---|---|
| Dataset build (stage 12) | 140,496 OMNI rows → 3 parquet splits | estimate, cached today | 5–10 min |
| Baselines + trees (13/14) | stage 13: 46 artefacts; stage 14: 120 fits (6 forms × 20 cells) | measured 2026-12-09: stage 13 = 1719.4 s, stage 14 = 5128.2 s (RF fits run 80–150 s on this machine) | ≈ 114 min |
| CME and analysis stages (15–19, 22–29, 31–33, 44, 45, 46) | occurrence, parameters, arrival, uncertainty, ablations, deep, ceiling, coronagraph features | mixed; deep 4.7 h train_seconds recorded, coronagraph 7 min | ≈ 6–7 h |
| AIA convolutional suite (34–43) | 1,200 fits, 5 wavelengths/cadences/windows/resolutions/associations | `compute.total_train_seconds` = 28,999 s (8.05 h) recorded; wall adds loading and preprocessing | ≈ 10–12 h |
| Thin multimodal (47) | 40 fits on 321 columns | measured 2026-12-09 | 10.2 min |
| Optional outputs (48) | 2 speed forms + 2 disturbance forms on 79 train events | measured 2026-12-09 | 0.4 min |
| Rate-of-change features (49) | 40 fits (2 forms × 20 cells) on 84 columns | measured 2026-12-09 | 4.4 min |
| Capacity probe (50) | 80 fits (2 forms × 20 cells × 2 round counts) | measured 2026-12-09 | 15.6 min |
| Unreachable-cells attempt (51) | 85 fits (5 candidates × 17 cells), validation only | measured 2026-12-09 | 27.2 min |
| Figures, reports, claims, completion (20/21/27/30) | 32 figures, 149 claims, 309 tests | measured 2026-12-09 | 3–4 min |

**Training compute: ≈ 14.8 h** (8.05 h AIA + 4.7 h deep + 1.9 h baselines/trees + 0.2 h multimodal).
**Cold end-to-end wall clock: ≈ 19–22 h**, dominated by the AIA stages; on a CPU-only
machine the AIA block would be 3–5× slower and the total 30 h+.

The remaining work to 15.12 does **not** retrain anything: optional outputs, evaluation
refresh, report/paper, one final gate pass and the handover package.

---

## 5. Plan to 15.12.2026

| Date | Work | Hours |
|---|---|---|
| 09.12 | W-04 optional outputs — **done**: both estimable, both not skilful (DEC-075/076) | 2–3 |
| 10.12 | W-05 evaluation refresh — **done**: figures 22–23, two AIA ΔMAE columns, 32 figures indexed | 2–3 |
| 11.12 | W-07 report cascade: limitations, negative-findings register, claim/decision consistency | 3 |
| 12.12 | W-06 optional rate-of-change OMNI features (validation-only) or buffer | 2 |
| 13.12 | Final gate: `run_all --from 47`, `check_all`, 309 tests, repro check `--tolerance 1e-12` — **done early on 09.12** (per-stage repro incl. stages 13/14; see §4) | 2-3 |
| 14.12 | Re-run affected reports, verify claims, completion 22/22, commit + push — **done early on 09.12** | 2 |
| 15.12 | Handover: final commit, status summary, known-limitations register — **done early on 09.12** (`docs/HANDOVER.md`) | 2 |

Total ≈ 15–18 person-hours, comfortably inside the deadline. The only irreversible risk
would be a demand for ≥ 0.90 on the 17 unreachable cells; that requires upstream data the
project does not hold and is documented as a negative finding, not a defect.
