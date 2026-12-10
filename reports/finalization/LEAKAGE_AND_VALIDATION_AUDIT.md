# Phase 7 — Leakage & Validation Audit (2026-12-09)

Re-audit of the full pipeline. Evidence: executed probes today + dataset registry.
Frozen split unchanged: train 2010-2016, val 2017-2019, test 2020→2026-01-10
(`configs/splits.yaml`, embargo purging max-horizon rows at boundaries).

## Feature-by-feature availability (summary; full table in `feature_availability_table.csv`)

69 registry rows generated from `dataset._registry_rows()` with units and windows:

| Family | n | Availability lag | Causal at issue time t? |
|---|---:|---|---|
| instantaneous (10 BASE_VARS) | 10 | 0 h | Yes — measured at L1 at t |
| lag (4 params × 1/3/6/12/24/48 h) | 24 | = lag | Yes — past observations only |
| rolling mean/std (6/12/24 h trailing) | 24 | 0 (window ends at t) | Yes — trailing windows only |
| calendar | 6 | 0 | Yes — known in advance |
| geomagnetic (Kp/Dst/Ap/AE + Kp×10) | 5 | — | **Excluded from default features** (`allowed_default=False`, ablation only, DEC-005) |

**Negative availability lags: 0.** Every default input is observable at or before the
prediction issue time t. The 64-feature `manifest_core.json` feature list contains
**0 geomagnetic columns and 0 duplicates** (executed check).

## Specific leakage checks

| Vector | Verdict | Evidence |
|---|---|---|
| Future target leakage | PASS | Targets built by shifting labels forward (y at t+h) in `make_targets`; empirical: 2,000 sampled test rows satisfy y_true == OMNI(t+6h) exactly |
| Rolling-window leakage | PASS | Trailing windows only in `build_features`; deep `hourly_window_mask` requires hourly-regular lookback within split frames |
| Normalisation leakage | PASS | Deep pipeline fits medians/means/stds on **train only** (`assemble_arm`); tree pipelines fit imputer/scaler per-fit on train slice only (`make_model` Pipelines in `run_one`) |
| Sequence overlap | PASS | Deep windows never cross split boundaries (per-split frames + mask); SW embargo purges boundary rows per horizon (splits.yaml, DEC-004) |
| Train–test overlap | PASS | Timestamp-assigned chronological splits; verified ranges contiguous & disjoint |
| Event-level leakage | PASS | CME tasks use documented associations; primary arrival set is event-level (79/9/89); stage-48 label columns (`v_icme`, `dst_min`, arrival times) asserted absent from disturbance design (contract test) |
| Duplicate images/events | PASS | OMNI 0 duplicate timestamps; CDAW 0 duplicate IDs; AIA cache 5,625 unique dates |
| Future catalogue info | PASS | Stage-23/44 models use eruption-time quantities only; post-arrival catalogue fields excluded from inputs (LABEL_COLUMNS guard) |
| Future geomagnetic info | PASS | Kp/Dst/Ap/AE absent from all default feature sets; used only as stage-48 *target* (`dst_min`) and in the labelled geomagnetic ablation |
| Target-derived features | PASS | Rate features (stage 49) and long lags (stage 51) are differences/lags of inputs at ≤ t; no target column enters any design matrix (contract tests) |

## Validation protocol
- All model selection (stage-14 form choice, stage-32/45 deep gate, calibrator choice)
  uses the validation split only; test is read once per committed cell.
- Probe stages 49/50 read test once under pre-registered paired statistics with **no
  adoption**; stage 51 is validation-only by construction (contract test asserts no
  test metrics exist in its artefact).
- Event-level separation: arrival/disturbance tasks split by event year bands matching
  the frozen chronological split; no event appears in two splits (event_id unique per row).

## Verdict
**PASS — no leakage found in any executed check.** The two structural caveats are
documented limitations, not leakage: (1) disturbance probability is conditioned on a
documented Earth association (DEC-076); (2) geomagnetic indices would leak same-hour
response information if ever admitted as inputs, which is why DEC-005 excludes them.
