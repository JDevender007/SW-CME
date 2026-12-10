# Limitations — classified (2026-12-09)

## Implemented and evaluated (verified this session)
- Solar-wind regression, 20 cells: all beat persistence; 17/20 unreachable at R² 0.90
  with causal L1 inputs (stage 33 ceiling; stages 49–51 confirm from every side).
- CME occurrence (halo/any × 6/12/24 h): near chance from L1 (ROC-AUC 0.54–0.71) —
  causally ill-posed from L1 state; published as a negative result.
- CME parameters (speed/width/PA): worse than climatology (R² < 0).
- Arrival time: LightGBM MAE 13.47 h, 56 % within ±12 h (n=89 documented associations).
- Earth-directed classification: forecast PR-AUC 0.1087 vs base 0.0913; nowcast 0.5040.
- Optional outputs: arrival speed and disturbance estimable but not skilful (DEC-076).
- Fusion: CME-aware features hurt (X-001); thin OMNI+AIA hurts 40/40; full ablation
  completion (stage 52) helps in no arm; tripled rounds hurt 40/40; rates split by form.

## Implemented but not independently verified (this finalization)
- Deep-model **mm-arm checkpoint inference** (metrics recomputed from predictions for
  all 177 fits; base-arm checkpoint inference bit-exact on GPU — see
  `reports/finalization/DEEP_MODEL_INDEPENDENT_VERIFICATION.md`).
- Stage 52 ablation **reproduction re-run** (first run committed in working tree;
  checkpoint re-run follows the established pattern after review).

## Committed results only (not freshly reproducible)
- AIA stages 35–43 (6-hourly corpus + SWP channels removed 07.12, DEC-071/N-20).
  Committed metrics/configs stand as previously committed; never claimed as reproduced.

## Not estimable
- Coronagraph arrival arm on the frozen test split: 0/89 primary events covered
  (frames end 2020-10-07; first test event 2020-12-07). DEC-072.
- OMNI+LASCO ablation arm and any five-branch attention network (DEC-085/086).

## Not available
- STEREO COR1/COR2 data (never held; LASCO browse only).
- AIA 6-hourly image corpus (re-acquisition specified, approval-gated).
- `aiapy` (not installed, not imported — gap G-02); source-location labels for CME
  parameter regression (absent from the frozen catalogue extract).

## Not tested
- Deep-model attribution (Integrated Gradients / Grad-CAM / attention analysis).
- Inference latency at production scale beyond the Phase-12 benchmark scope.
- Corrupt-input fuzzing beyond missing-file / corrupt-FITS / NaN / duplicate-timestamp cases.
- Quantile-regression and ensemble-spread uncertainty estimators (conformal + calibration
  are the committed UQ methods; both honestly under-cover/miscalibrate on test, §2.4).

## Standing scientific caveats
- Test period = solar-cycle-25 rise vs cycle-24 training decline (regime shift).
- Disturbance probability is conditioned on a documented Earth association:
  P(storm | associated ICME), never P(storm | any CME).
- Catalogue acceleration fitted in the LASCO field of view and propagated over 1 AU is
  invalid (stage-48 physics arm MAE 1,198 km/s); `physics_observed` is diagnostic only.
- Feature importance is associational, not causal.
