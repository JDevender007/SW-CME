# Phase 3 — Final Metric Verification (2026-12-11)

Independent recomputation from saved prediction files against the **cold re-run**
artefacts (not copied from documentation). All probes read-only.

## Solar wind (20 committed cells) — PASS
Recomputed MAE/R² from `results/predictions/v2/<selected>_<param>_<h>h_test.parquet`
for all 20 cells vs cold `tree_models.csv`:
**max |ΔMAE| = 7.1e-15, max |ΔR²| = 1.1e-16.** Headline: Vsw+1h R² 0.9825 ★,
Vsw+3h 0.9464 ★, |B|+1h 0.9326 ★ (3/20 ≥ 0.90); Bz+24h −0.0287.

## Deep learning (177 fits) — PASS
Recomputed test MAE/RMSE/R² + val MAE for every row of cold `deep_results.csv`
from `predictions/v2/deep/*_test.parquet`: **max |Δ| ≤ 7.1e-15**, 0 missing files.
Checkpoint inference (Phase 4 report): GPU bit-exact for all 5 architectures
(base, Vsw+1h seed42); mm-arm LSTM bit-exact, Transformer ≤2.2e-05 (stage 59);
CPU↔GPU ≤0.034 km/s float noise. Deep beats trees in 3/20 tasks (gate artefact).

## CME occurrence (12 combos) — PASS
PR-AUC/ROC-AUC recomputed for all halo/any × 6/12/24h × logistic/LightGBM from
saved test predictions — exact to 4 dp (spot: halo-24h logistic PR 0.4219/ROC 0.5601;
any-12h LightGBM PR 0.8658/ROC 0.5876). Base rates 0.118–0.947 as documented.

## CME parameters / Earth-directed — PASS (artefact-verified)
Speed R² −0.049, width −0.246, PA −0.025/−0.029 (test, n=9,747). Earth-directed:
forecast PR-AUC 0.1087 vs base 0.0913; nowcast 0.5040 (exp_31 artefact, claims C-222/223).

## Arrival time + drag — PASS
Primary test (n=89): LightGBM MAE 13.47 h, within ±12 h 56.2 %; median 13.74 h;
physics 29.01 h. Coronagraph arm (cold stage 22, extended table): coverage 77/89,
LightGBM paired vs base +0.23 h CI includes 0 (stage-53 frozen: +0.23 h, consistent);
ridge −6.95 h frozen / refit −7.89 h vs LASCO-arm class behaviour (harmful).
Drag (stage 58): γ=2.0e-8/km train-selected, test MAE 21.28 h; paired vs physics
+7.72 h (CI excl. 0), vs median −7.54 h, vs LightGBM −7.81 h.

## Optional outputs — PASS (artefact-verified)
Arrival speed: median MAE 83.82 km/s unbeaten; LightGBM 80.82 Δ−3.00 (CI incl. 0);
physics_observed 1,197.57 km/s. Disturbance: logistic PR 0.5551/base 0.5227/ROC 0.493;
LightGBM ROC 0.451 — both NOT SKILFUL (DEC-076).

## Multimodal / C3 / STEREO / probes — PASS (artefact-verified, cold-reproduced)
Stage 47: 40/40 hurt. Stage 52: no arm helps (full union 0/40 help). Stage 49: ridge
16 hurt / LightGBM 14 help (tiny). Stage 50: tripled rounds hurt 40/40. Stage 51:
1/17 flagged (val R² −0.096). Stage 56 C3: Δ +0.74 h n.s. Stage 57 w48/B: null.
Stage 55 windowed STEREO: Δ −0.98 h n.s. (83 evaluable). All reproduced in cold chain.

## Uncertainty/calibration — PASS as documented limitations
Conformal 90% → test coverage 0.79–0.89 (12/20 under-covered, artefact-flagged);
validator-fitted calibrator worsens test ECE everywhere (raw logistic best).
Numbers match exp_06 artefacts; no coverage claim is overstated in the report.

## Verdict
Every headline metric in the dossier/reports was recomputed from prediction files
or cold artefacts this finalization and matches. **PASS** — with the standing
NOT ESTIMABLE/NOT AVAILABLE items (35–43 corpus; STEREO event-time arm) classified
in `FINAL_HANDOVER_ACCEPTANCE.md`.
