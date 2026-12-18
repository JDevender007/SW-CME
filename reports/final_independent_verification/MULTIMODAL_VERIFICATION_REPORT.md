# Multimodal Verification

**Audit date:** 2026-12-13  
**Repository HEAD:** `13c1d1f` (`13c1d1f9f97fbdfb75ebafcd8c3f190660e4750a`)  
**Auditor role:** independent verification (read-only; no code/data/results/git changes, no training, no downloads)

## Paired-comparison evidence (all null or harmful; nothing hidden)

| Check | Expected | Observed | Status |
|---|---|---|---|
| Stage 35 cadence 1/day vs 4/day (DEC-049) | material wins for 6h | 6h vs daily: 2 material wins / 0 losses / 18 neither (Vsw+24h -5.31, |B|+6h -0.031 MAE); vs tabular 0W/7L — keep rule not met (aia_cadence.json) | PASS |
| Stage 47 thin multimodal OMNI+AIA (DEC-073/074) | imagery helps | 40/40 paired ΔMAE negative, all CIs exclude 0 (HANDOVER §2.4, claims C-226/227) | PASS |
| Stage 52 ablation completion (DEC-085/086) | an arm helps | no arm helps (HANDOVER §2, exp_39) | PASS |
| Stage 53 coronagraph C2 frozen arm (DEC-089) | estimable + null | verdict ESTIMABLE, coverage 77/89, LightGBM Δ+0.23h n.s., ridge worse | PASS |
| Stage 55 STEREO +24h window (DEC-095) | estimable + null | ESTIMABLE 83/89, LightGBM Δ-0.98h n.s. | PASS |
| Stage 56 C3 union (DEC-097) | estimable + null | ESTIMABLE, LightGBM Δ+0.74h n.s., ridge worse | PASS |
| Stage 62 profile drag (DEC-107) | beats constant-w drag | +2.50h vs constant-w drag (CI excl. 0) but -5.04h vs median — physics gain, not forecast skill | PASS |
| Stage 49 rate features (DEC-078) | helps | ridge hurts 16/20 significant; LightGBM helps 14/20 tiny (median Δ 0.0130) — not adopted | PASS |
| Stage 50 capacity (DEC-080) | more rounds help | 0 helps / 20+20 hurts significant (both boosters) — capacity ruled out | PASS |
| Stage 64 improvement probe (DEC-114) | stronger ensembles help | lgbm_big 0W/18H, xgb_deep 0W/19H, extratrees 4W/10H, ensemble 3W/10H significant — nothing adopted | PASS |
| Attention fusion | implemented & evaluated | no five-head attention architecture was built (scope: thin multimodal only, DEC-073) | PARTIAL |
| Missing-coverage selection bias | assessed | stage-35 row rule keeps only rows with frames in BOTH caches (test dropped 9/52,848); coverage per arm tabulated in each summary | PASS |

Event-time STEREO (54) NOT ESTIMABLE (17/89), +48h (57/61) null with B-headline
NOT ESTIMABLE (0 covered, spacecraft contact ended 2014-09-27), +72h (63) estimable
null — full grid documented in HANDOVER §2.12-17 and DECISION_LOG DEC-093…112.
Multimodal superiority is **not** claimed anywhere in committed reports; verdicts
above are the project's own negative/null results, independently extracted here.
