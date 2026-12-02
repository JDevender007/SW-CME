# Project Overview — Integrated ML Framework for Solar Wind Forecasting and CME Tasks

**Project root:** `VSSC_SOLAR_WIND_CME_FORECASTING/`
**Status:** **v2 complete.** All results below are regenerated from artefacts on disk by
`scripts/21_reports_v2.py`; every number has a row in `docs/CLAIM_LEDGER.md` and every design
choice has an entry in `docs/DECISION_LOG.md`. The previously cited
`reports/PROJECT_COMPLETION_REPORT.md` does not exist and the reference was removed on
2026-11-24.
**Replaces:** the legacy prototype (preserved read-only under `archive/` — `Sample/`,
`legacy_models/`, `legacy_results/`, `legacy_reports/`), whose metrics were invalidated by
audit (see `reports/project_audit/PROJECT_AUDIT.md`).

## Objectives (as built in v2)

1. Forecast near-Earth solar wind speed, proton density, field magnitude and Bz at
   +1/+3/+6/+12/+24 h from L1 in-situ observations.
2. Test whether SDO/AIA daily imagery adds skill at +24/+48/+72/+96 h, with the
   propagation delay applied and the solar-cycle component removed.
3. Provide probabilistic CME-occurrence output at 6/12/24 h windows, scored with PR-AUC and
   calibration rather than accuracy.
4. Provide an **attribution baseline** for CME speed/width/position angle, explicitly not an
   operational nowcast (no coronagraph imagery is held).
5. Quantify uncertainty (split-conformal), test calibration transfer across the solar cycle,
   and ablate the excluded geomagnetic indices.
6. Predict CME transit time from eruption-time catalogue quantities and pre-event L1 state,
   and test whether in-transit CME knowledge improves the L1 forecast (claim X-001).
7. Report seed robustness, activity-regime dependence, and a hash manifest for every model
   and prediction artefact.
8. Attribute the solar wind skill to feature families (leave-one-family-out ablation) and
   quantify how decisive the validation-only model choice was, as a caveat rather than a
   re-selection.

## Data

| Source | Content | Coverage |
|---|---|---|
| NASA OMNIWeb (hourly) | 24 plasma/field/index parameters | 2010-01-01 → 2026-01-10 (140,496 rows) |
| SDO/AIA via JSOC daily synoptic | 00:00 UTC images, 193 Å & 211 Å, 1024×1024 compressed FITS | 2010-05-13 → 2025-12-31 (11,300 files) |
| CDAW CME catalog | 42,342 CMEs, of which 3,762 are halo | 1996 → 2026 (project scope 2010–2025) |

Raw data lives read-only in `data/raw/` (provenance in `reports/project_audit/FILE_MOVEMENT_LOG.csv`).

## Headline findings (all verified from artefacts)

- **Solar wind speed at +1 h is persistence-dominated.** The selected model reaches test MAE
  8.401 km/s against the v2 persistence baseline of 8.617 km/s, i.e. +2.5 % skill with 95 % CI
  [8.230, 8.566]. Skill grows with horizon to +10.6 % at +24 h. All 20 parameter/horizon tasks
  beat persistence (minimum +2.4 %).
- **The pre-v2 claim of R² = 0.994 and MAE = 3.98 km/s is irreproducible.** Independent
  retraining with the legacy hyperparameters lands at MAE ≈ 8.50 km/s, i.e. persistence. All
  v1-era numbers (including the v1 persistence MAE of 8.483 km/s) come from a different row
  population and must never be quoted alongside the v2 values (DEC-019).
- **Residual targeting is the dominant model form.** Trees fitted on `y(t+h) − y(t)` rather
  than `y(t+h)` beat the level form at nearly every horizon, because the residual form starts
  from persistence instead of having to reproduce it (DEC-021).
- **CME occurrence is not forecastable from L1 state.** Measured ROC-AUC is 0.536–0.560 for the
  halo label against a chance of 0.5. A CME is launched before any L1 signature exists, so the
  task is causally ill-posed from in-situ data; it is published as a negative result rather
  than tuned until the numbers look better (DEC-022).
- **Daily AIA imagery carries usable signal only after cycle removal.** Absolute AIA
  statistics degrade the test forecast at all four horizons (largest +30.9 km/s at +48 h)
  because they act as a solar-cycle index. Cycle-removed AIA significantly improves +72 h
  (−1.91 km/s) and +96 h (−4.71 km/s) on all three seeds tested, so the gate returns
  `keep_daily_cadence` and a 6 h download is **not** requested (DEC-009, DEC-023, DEC-025).
- **Geomagnetic indices add almost nothing.** Adding Kp/Dst/Ap/Ae changes relative MAE by at
  most 1.4 %, which justifies excluding them by default (DEC-005).
- **Uncertainty and calibration fail across the cycle boundary, and that is reported.** All 20
  conformal intervals under-cover the test period; a calibration map fitted on the 2017–2019
  minimum is actively harmful, while a training-period out-of-fold map recovers most of the
  loss. Neither failure is patched by widening intervals until they look right (DEC-024,
  DEC-026).
- **CME transit time is not predictable from eruption-time catalogue quantities alone.**
  Constant-speed propagation (`1 AU / v`) gives MAE 29.0 h, worse than a climatological
  constant of 13.7 h; the learned models reach 13.5–14.9 h without beating that constant.
  With 9 validation events nothing is selected on validation: four forms are fixed a priori
  and all are reported (DEC-027).
- **Knowing that a CME is in transit does not improve the L1 forecast (claim X-001 rejected).**
  Five causal in-transit features make the Vsw test MAE worse at every horizon
  (+0.08/+0.24/+0.51 km/s at +6/+12/+24 h), significant on all three seeds at +12 h.
- **Skill is regime-dependent.** Against persistence the model gains +3.6 % to +10.8 % in
  storm conditions (target ≥ 600 km/s) but *loses* up to 16 % in quiet conditions beyond
  +3 h. A quiet-time user is better served by persistence.
- **Seed choice does not move the headline.** Re-fitting the selected models at seeds 7 and
  2024 changes Vsw test MAE by at most 0.12 km/s; the sign of skill is unchanged.
- **The skill sits in the instantaneous measurements.** A leave-one-family-out ablation over
  five horizons and three seeds (DEC-035) shows the instantaneous block carries it
  (+0.29 to +1.23 km/s when removed, significant at all three seeds at every horizon),
  while the lag/rolling block never clears the pre-registered all-seed gate. Calendar
  features are *harmful* on test at +6/+12/+24 h but do not confirm on validation, so no
  calendar-free feature set is adopted — that would be tuning on test.
- **The validation-based model choice is decisive in only half the tasks, and that is
  reported (DEC-036).** Re-ranking the six candidates on the rows they all share makes the
  choice decisive in 10 of 20 tasks; the largest effect is 1.87 % of the selected model's
  MAE and at most 0.170× its margin over persistence, so **no task** could have flipped from
  "beats persistence" to "loses to persistence". Nothing is re-selected.
- **The 98 % target is met for 1 of 20 regression tasks.** Only Vsw at +1 h reaches R² ≥ 0.98.
  `reports/TARGET_98_SCORECARD.md` states the gap and its physical cause for every other task;
  reaching 0.98 on Bz at +24 h would require leakage (DEC-010).

## Layout

```
VSSC_SOLAR_WIND_CME_FORECASTING/
├── config/                 # paths.yaml — filesystem locations only
├── configs/                # splits.yaml — dates, embargo, horizons, label policy
├── src/vssc_sw/            # canonical package; v2/ holds the validated pipeline
├── scripts/                # 12..32 v2 stages, plus run_all_v2.py
├── tests/                  # pytest: leakage, embargo, causality, manifest contracts
├── data/                   # raw (read-only), processed/v2, manifests (incl. model sha256)
├── models/v2/              # trained artefacts
├── results/exp_01..exp_19/ # one directory per experiment
├── results/figures/v2/     # 20 figures, each PNG + PDF + source CSV
├── reports/                # RESEARCH_REPORT, PAPER_DRAFT, TARGET_98_SCORECARD, audit
└── docs/                   # governance, model card, data sources, troubleshooting
```

## Reproduce everything

```powershell
python scripts\run_all_v2.py        # stages 12..32, figures and reports last
python scripts\check_all.py         # lint + types + contract suite (76 tests)
python scripts\compare_results.py   # does the tree reproduce HEAD numerically?
```

The last stage re-renders the claim ledger from the artefacts and fails if the file has
drifted, so "the ledger says X" is checked against `results/` on every full run.

`compare_results.py` is the reproducibility check (DEC-044): it parses the tree and a
git revision and compares every scientific number, counting run-time fields such as
`train_seconds` separately instead of crediting them as reproduction. It is how COR-11
was found - stage 13 reproduced every metric exactly, but its committed artefact had
been written three commits earlier.

Individual stages: `python scripts\run_all_v2.py --only 14` (labels, so `--only 18b`
works) or `--from 15`, which resumes in execution order (`--from 20` = figures and
reports only). `--dry-run` prints the plan without running anything.
