# Handover — VSSC Solar Wind & CME Forecasting

**Scope (DEC-075 context, `docs/TODO.md` authoritative):** research pipeline,
trained forms, valid evaluation, reproducible artefacts, negative findings.
No website, dashboard, API or app. No claim may appear in a report or paper
unless it has a row in `docs/CLAIM_LEDGER.md`. **Do not chase R² ≥ 0.90 on the
17 unreachable cells;** 3 of 20 are reachable. No split, threshold or committed
metric is changed.

---

## 1. What is delivered

| Deliverable | Where |
|---|---|
| Causal dataset build, leakage checks, frozen split | `src/vssc_sw/v2/`, `scripts/12_build_dataset_v2.py`, `docs/PROJECT_METHODOLOGY.md`, `docs/DATA_DICTIONARY.md`, `docs/DATA_SOURCES.md`, `docs/DATA_PREPROCESSING.md` |
| Prediction pipeline: 20-cell regression (4 params × 5 horizons, residual targets), baselines, frozen forms, stage 22 CME transit, stage 48 optional outputs | `src/vssc_sw/v2/`, `scripts/13_*`–`scripts/48_*.py` |
| Valid evaluation: paired bootstrap, conformal, calibration, paired multimodal, event-level; accuracy vs R² kept distinct | `src/vssc_sw/v2/eval.py`, `uncertainty.py`, `results/exp_03_trees/`, `results/exp_34_multimodal_thin/`, `results/exp_35_optional_outputs/` |
| Frozen artefacts | `results/` (committed); `models/` (local cache, gitignored, 25.3 GiB, nothing unnecessary added) |
| Report + paper | `reports/RESEARCH_REPORT.md`, `reports/PAPER_DRAFT.md`, `reports/PROJECT_COMPLETION_REPORT.md`, `reports/TARGET_98_SCORECARD.md`, `reports/ACCURACY_CEILING.md`, `docs/FIGURE_CATALOG.md` (32 figures), `docs/MODEL_CARD.md`, `docs/MODEL_EVALUATION.md`, `docs/MODEL_ARCHITECTURE.md`, `docs/MODEL_TRAINING.md` |
| Registers | `docs/DECISION_LOG.md`, `docs/CLAIM_LEDGER.md`, `docs/TODO.md`, `CHANGELOG.md`, negative-findings register `reports/RESEARCH_REPORT.md` §4b + `docs/TODO.md` §8 |
| Ordered pipeline | `scripts/run_all_v2.py`; checks `scripts/check_all.py`, `scripts/27_verify_claims.py`, `scripts/30_completion_report_v2.py`, `scripts/compare_results.py` |

**Frozen split:** train 2010–2016, validation 2017–2019, test 2020→2026-01-10;
split never modified. **Frozen inputs never touched:** `archive/`,
`reports/project_audit/`, `download_manifest_daily.csv`, `download_manifest_6h.csv`,
`download_manifest_channels.csv`. No API key in the repo. Never touch
`docs/TODO.md` history; append.

## 2. Findings to carry forward (evidence class `[VERIFIED-RESULT]`, claims cited)

Read `reports/RESEARCH_REPORT.md` §4b for the 11-entry negative register. Headline:

1. **Only 3 of 20 regression cells can reach R² 0.90** with these inputs
   (claim C-201); 17 are documented negative results, not defects. Never present
   classification accuracy and regression R² as interchangeable.
2. **CME arrival speed is not built as a usable forecast.** Arrival *time* (transit
   hours, stage 22) exists; arrival *speed* (`v_icme`) was tested as stage 48 and
   is **not skilful** (C-228–C-229): no arm beats the train-period median; `v_linear + a·tau` is
   physically invalid when catalogue acceleration is extrapolated over 1 AU;
   `physics_observed` is a diagnostic, **not** a forecast.
3. **CME-associated disturbance** (`dst_min ≤ −50 nT`) was tested as stage 48
   and is **not skilful** (C-230); output exists but must not be presented as a
   working forecast. Conditioning is structural: P(storm | documented
   association), not P(storm | CME). `dst_min` may be a target, never an input.
4. **Thin multimodal** (OMNI + daily AIA 193/211, stage 47, DEC-073/074):
   40 of 40 paired ΔMAE negative, every interval excludes zero; imagery does
   not improve the frozen tree forms (C-226, C-227). CME-aware in-transit
   features hurt (X-001).
5. **Coronagraph arm evaluated after acquisition completion** (stages 46/53,
   DEC-088…090): primary test coverage 77/89; frozen LightGBM Δ +0.23 h (CI includes
   0), ridge significantly worse. Estimable and null — supersedes the earlier
   NOT ESTIMABLE entry. C3 series partially acquired (117 rows, resumable).
6. **AIA stages 35–43:** committed results only, source corpus removed; **not
   freshly reproduced**; verdict for training inputs on which channels stage 43
   adopted is per-channel, training on 193/211 for the frozen cells.
   Coronagraph acquisition stage S-06 not run.
7. **CME parameter regression is negative** (N-21); **CME occurrence at chance**
   (N-22 + occurrence section); **CME speed/width/PA** worse than climatology.
8. Small-sample and regime limits, conformal under-coverage, calibration not
   transferring, print-block bootstrap choices, selection sensitivity — all in
   `reports/RESEARCH_REPORT.md` §4.
9. **Rate-of-change features are not adopted** (stage 49, DEC-078/079): ridge is
   significantly hurt in 16 of 20 cells; LightGBM gains in 14 of 20 stay under
   ~2 % of MAE. The feature block changes no committed cell.
10. **Tripled boosting rounds hurt everywhere** (stage 50, DEC-080/081): 40 of 40
    comparisons significantly worse. Capacity is not the binding constraint —
    accuracy is bounded by the information in the causal L1 inputs.
11. **The unreachable-cells attempt also fails** (stage 51, DEC-082/083, validation
    only): tuned boosters, ensembling and 72/168/648 h recurrence lags flag 1 of 17
    cells promising, with validation R² still negative there. Nothing adopted.
12. **STEREO arm not estimable at the event-time join** (stage 54, DEC-093/094):
    features extracted for all 2,123 verified frames, but only 17/89 test events
    have both STEREO-A instruments within 48 h before the event (LightGBM null,
    ridge harmful there). A post-eruption windowed design would need a new decision.
13. **Windowed STEREO arm estimable and null** (stage 55, DEC-095/096): features
    as-of eruption+24 h cover 83/89 test events; LightGBM paired Δ −0.98 h (CI
    includes 0), ridge harmful. Item 4 closed under both join designs.
14. **C3 arm, STEREO +48h/B arms, drag baseline all null-or-worse** (stages 56–58,
    DEC-097…102): C3 LightGBM Δ +0.74 h n.s.; +48h/B LightGBM Δ −0.45/+0.57 h n.s.;
    drag (γ=2.0e-8/km train-fitted) beats naive physics but loses to median/LightGBM.
    Stage-59 polish: mm checkpoint inference bit-exact (LSTM), IG/Grad-CAM computed.
15. **C3-only and STEREO-B headline closings** (stages 60–61, DEC-104…106): C3-only
    LightGBM Δ −0.51 h n.s. (76 covered); +48h reproduces null; B-headline NOT
    ESTIMABLE on test (0 covered — B ended 2014), train diagnostic in-sample only.
16. **Ambient-profile drag improves physics, not forecasts** (stage 62, DEC-107/108):
    Carrington-recurrence profile Δ +2.50 h vs constant-w drag (CI excludes 0) but
    still −5.04 h vs median. Supervisor sign-off + paper circulation approved (DEC-109).
17. **STEREO grid exhausted** (stage 63, DEC-105/112): +72h window estimable (38) and
    null; B-headline NOT ESTIMABLE on test (0 covered — B ended 2014), train diagnostic
    in-sample only. No STEREO variant helps at any causal join.

## 3. Reproduce

```bash
python -m pip install -e .[dev]
python scripts/run_all_v2.py              # full pipeline, in order
python scripts/run_all_v2.py --from 47    # resume at a stage
python scripts/run_all_v2.py --only 48    # run one stage
python scripts/check_all.py               # ruff + mypy + pytest
python scripts/compare_results.py --tolerance 1e-12   # numerical reproducibility vs committed
```

* **Data** must be restored (`data/raw/omni`, `data/raw/cme`, `data/processed`,
  `models`); nothing here downloads a corpus; no bulk downloads. See
  `docs/RUNBOOK.md`, `docs/TROUBLESHOOTING.md`, `docs/PROJECT_STATUS_2026-12-09.md`
  (accuracy inventory + runtime budget), `docs/DECISION_LOG.md` for why.
* **Cost:** training ≈ 13.6 h; cold end-to-end ≈ 17–20 h on this machine;
  printed per-stage timings in `results/logs/`. Warm-cache re-runs are minutes.
* **Strictness:** committed artefacts are strict JSON; reproducibility check is
  `--tolerance 1e-12`; re-runs in place leave `results/` identical except
  wall-clock keys; `scripts/compare_results.py` names any drift.
* **What was verified on 09.12.2026** (see DECISION_LOG appendix rows and
  commits `5a6b8c0`, `01845e1` etc.): stage 12 dataset rebuild; stage 13
  baselines (29 min, 46 artefacts identical); stage 14 trees (85 min, 123
  artefacts identical at `--tolerance 1e-12`); stage 47; stage 48; stage 49
  rate-of-change (262 s); stage 50 capacity probe (938 s); stage 51
  unreachable-cells attempt (1630 s, validation-only); stage
  20→21→27→30; whole-tree comparison vs HEAD; `check_all.py`; 322 tests;
  ruff + mypy; claims re-verification `145/145 matched, 0 drifted`;
  completion `22/22 PASS`, 5 documented gaps.

## 4. Evidence classes

Every finding carries `[VERIFIED-RESULT]`, `[VERIFIED-DATA]`, `[LITERATURE]`,
`[INFERENCE]`, `[SPECULATION]`, `[NOT-ESTIMABLE]`, or `[COMMITTED-ONLY]`
(AIA 35–43); `results/exp_20_ceiling/`, `claim_verification.json`, `completion`
gate checks enforce traceability. Claims referencing numbers not in the ledger
must not be quoted.

## 5. What is NOT done / optional remaining work

* **W-06 rate-of-change features:** done and measured (DEC-078/079); not adopted,
  no committed cell changed.
* **W-08 full cold run** `run_all --from 12`: per-stage reproducibility is
  verified (stages 12, 13, 14, 47, 48 and the 20→21→27→30 cascade re-run
  identical at `--tolerance 1e-12`); a single full cold rebuild has not been
  run, and stages 35–43 cannot be re-run at all (source corpus removed).
* **W-08 runtime extras:** `check_all.py`, `docs/DECISION_LOG.md` repro note
  `DEC-044`, `compare_results.py` checks.
* **Coronagraph:** C2 series completed to 2026-01-10 + features regenerated + frozen arm
  evaluated (stage 53, DEC-090). C3 partial (117 rows) resumable via the same downloader.
* Optional outputs remain negative; they must not block completion.

## 6. Known limitations

See `reports/RESEARCH_REPORT.md` §4 (numbered) + §4b (register), `docs/TODO.md`
§8, `reports/PROJECT_COMPLETION_REPORT.md`, `docs/MODEL_CARD.md`. Nothing in
this repository may claim a fresh reproduction of AIA stages 35–43 or any
improvement on a committed frozen cell.

## 7. Who decides

Risk, claims, scope and any change to frozen split, thresholds, inputs or the
committed 20-cell metrics are for the supervisor; record changes in
`docs/DECISION_LOG.md` (7 columns, `\|`-escaped pipes, next ID) and append
claims to `docs/CLAIM_LEDGER.md`. Keep every verified green milestone committed
and pushed; never push broken code.

---

## 8. Master finalization addendum (2026-12-09, DEC-085…087)

The master execution prompt was run in full: independent deep-model verification
(177/177 fits recomputed; checkpoint inference bit-exact on GPU), dataset recovery
assessment with acquisition specifications (approval-gated, nothing downloaded),
data-quality/leakage audits, SW error-by-regime analysis, CME final evaluation,
multimodal ablation completion (stage 52: no arm helps), uncertainty/explainability
audit, RTX 3050 inference benchmark, dependency lockfile + hardening tests, and
figures 27–32. Reports live in `reports/finalization/`; status summary in
`docs/FINAL_RESEARCH_STATUS.md`; classified limitations in `docs/LIMITATIONS.md`.
Changes from this finalization are **uncommitted in the working tree** pending
supervisor approval to commit/push (master prompt §19).
