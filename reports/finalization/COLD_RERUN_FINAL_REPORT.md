# Phase 2 — Cold Rerun Final Report (2026-12-11)

Detached cold re-run of every runnable stage (`run_all --only 12 13 14 15 16 17 18 18b 19
46 22 23 24 25 26 28 29 31 32 33 34 44 45 47 48 49 50 51 52 53 54 55 56 57 58 59 20 21 27 30`),
launched 2026-12-11 15:21, followed by whole-tree `compare_results.py --tolerance 1e-12`.
Stages 35–43 were **excluded by design** (6-hourly corpus absent — NOT AVAILABLE, not failed).

## Execution manifest (all stages exit=0)

| Stage | Runtime | Class |
|---|---:|---|
| 12 dataset | 3.3 s | reproduced |
| 13 baselines | 1485.1 s | reproduced (timings churn only) |
| 14 trees | 3903.4 s | reproduced |
| 15 occurrence | 161.1 s | reproduced |
| 16 CME parameters | 9.6 s | reproduced |
| 17 uncertainty | 13.7 s | reproduced |
| 18 AIA gate | 58.1 s | reproduced |
| 18b AIA seeds | 135.1 s | reproduced |
| 19 geomag ablation | 52.1 s | reproduced |
| 46 coronagraph features | 538.4 s | reproduced-with-intended-change (extended C2 table, DEC-088) |
| 22 arrival (+coronagraph arm) | 13.5 s | **drift-explained** (arm now evaluates, n=77 — see below) |
| 23 CME-aware | 145.5 s | reproduced |
| 24 seed robustness | 1313.4 s | reproduced-with-tolerance (4 cells at 1e-15 rel.) |
| 25 extremes | 2.8 s | reproduced |
| 26 manifest | 34.5 s | reproduced-with-intended-change (inventory growth) |
| 28 feature ablation | 144.0 s | reproduced |
| 29 selection sensitivity | 10.2 s | reproduced |
| 31 CDAW–DONKI | 10.4 s | reproduced |
| 32 deep (warm cache) | 26.9 s | reproduced (fits cache-hit) |
| 33 ceiling | 45.1 s | reproduced |
| 34 AIA image | 1002.0 s | reproduced (0 wins/7 losses as committed) |
| 44 Earth-directed | 36.7 s | reproduced |
| 45 CNN-LSTM (warm) | 47.1 s | reproduced |
| 47 thin multimodal | 655.7 s | reproduced |
| 48 optional outputs | 14.4 s | reproduced |
| 49 rate features | 468.5 s | reproduced |
| 50 capacity probe | 984.3 s | reproduced |
| 51 unreachable attempt | 1873.8 s | reproduced |
| 52 multimodal ablations | 2759.5 s | reproduced |
| 53 coronagraph coverage | 7.7 s | reproduced-with-intended-change (acquisition counts) |
| 54 STEREO arm | 154.7 s | reproduced (native-shape provenance emptied — copies existed) |
| 55 stereo windowed | 8.6 s | reproduced |
| 56 C3 arm | 329.9 s | reproduced |
| 57 stereo w48 | 7.0 s | reproduced |
| 58 drag model | 3.0 s | reproduced |
| 59 explainability | 14.1 s | reproduced |
| 20 figures | 41.8 s | reproduced (32 figures) |
| 21 reports | 4.1 s | reproduced |
| 27 claims | 3.0 s | PASS 141/141 |
| 30 completion | 113.5 s | PASS 22/22 |

Total stage time ≈ 16,636 s (4.6 h). **Failed: none. Skipped by design: 35–43.**

## Artefact compare verdict: DRIFT — 135 cells in 8 of 652 tracked files, all classified

| File | Cells | Classification |
|---|---:|---|
| `exp_10_cme_arrival/arrival.json` (71) + `arrival_coronagraph_test.csv` (40) | 111 | **Intended** (DEC-088/090): coronagraph arm now evaluates (test coverage 0→77); ridge refit on extended table differs (§DEC-103) |
| `data/manifests/model_manifest.{json,csv}` (6) | 6 | **Intended**: inventory growth 1015→1255 files, 164→404 models (stages 52–59 joblibs) |
| `exp_17_completion/completion.json` (5) | 5 | **Intended**: attestation refresh (317 tests, 103 decisions) |
| `exp_40_coronagraph_coverage/summary.json` (4) | 4 | **Intended**: acquisition counts C3 partial→complete |
| `exp_41_stereo_arm/summary.json` (5) | 5 | Cosmetic: native_shapes provenance empty on warm re-run (resize copies existed); elapsed ignored separately |
| `exp_12_seed_robustness.csv` (4) | 4 | **Tolerance**: RandomForest parallel-build float noise ~1e-15 relative, below reporting precision |

Everything else — including all 20 SW cells, deep summaries, occurrence, ceiling,
multimodal, probes 49–59 — is **bit-identical at 1e-12** (377 runtime cells ignored by design).

## Verdict
**PASS with explained drift (DEC-103).** The cold chain reproduces the entire runnable
pipeline; the only changed science is the coronagraph arm becoming evaluable, which is
the approved DEC-088 outcome. Stages 35–43 remain **NOT AVAILABLE** for fresh execution.
