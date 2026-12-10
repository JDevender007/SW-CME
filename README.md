# ISW-CME Forecasting System v2

[![CI](https://github.com/JDevender007/SW-CME/actions/workflows/ci.yml/badge.svg)](https://github.com/JDevender007/SW-CME/actions/workflows/ci.yml)

Leakage-controlled research pipeline for near-Earth solar wind forecasting and CME task modelling. Research code only — no website, dashboard, API or app.

## Headline (test period, validation-selected models)

* Vsw +1 h: MAE **8.401 km/s**, R² 0.9825, +2.5% vs persistence, 95% CI [8.230, 8.566].
* Horizons: 1, 3, 6, 12, 24 h for four parameters (Vsw, Np, |B|, Bz); all 20 tasks beat persistence.
* CME occurrence: PR-AUC and calibration, not accuracy. ROC-AUC 0.54–0.56 shows the task is not forecastable from L1 state and is published as a negative result.
* AIA gate: `keep_daily_cadence`; the 6-hourly corpus is acquired separately under DEC-037 (acquisition only, no reported result changes). Imagery as a direct model input is tested against the identical network without it (daily cadence: 0 material win(s), 7 material loss(es); 6-hourly cadence: 0 / 7; 3-frame window: 0 / 9; 128x128 resolution: 0 / 8; horizon-corrected centring: 0 / 7; catalogue launch time: 0 / 7; row-to-frame pairing destroyed: 0 / 6; wider branch: 1 / 11; central-crop field of view: 1 / 5 vs full disk, 0 / 11 vs tabular), so it is not kept.
* CME transit time: 13.5 h MAE against a 13.7 h climatological constant — no gain, reported as a negative result.
* CME-aware forecasting: adding in-transit CME features makes the 6–24 h speed forecast worse; blocked claim X-001 is rejected.
* Optional outputs (DEC-076): CME arrival speed and CME-associated disturbance are both estimable — the labels exist — and both are **not skilful**; published as negative findings, not as deliverable forecasts.
* Skill is regime-dependent: better than persistence in disturbed/storm conditions, worse in quiet conditions beyond +3 h.
* The 98 % target is met for 1 of 20 tasks (Vsw +1 h); see `reports/TARGET_98_SCORECARD.md` for the gap and its physical cause everywhere else.

## Read next

* `reports/RESEARCH_REPORT.md` — full results with CIs.
* `reports/PAPER_DRAFT.md` — paper-shaped write-up.
* `reports/TARGET_98_SCORECARD.md` — the 98 % question, task by task.
* `reports/PROJECT_COMPLETION_REPORT.md` — stage-30 completion attestation with its evidence.
* `docs/CLAIM_LEDGER.md` — one row per claim; nothing may be quoted without one.
* `docs/MODEL_CARD.md` — intended use and known limitations.

## Reproduce

```bash
python scripts/run_all_v2.py
```

Each stage writes its own log to `results/logs/` and its artefacts to `results/exp_XX/`. Stages are independent and can be re-run individually.

## Layout

```
configs/splits.yaml        split contract, embargo rule, horizon list
src/vssc_sw/v2/            dataset, models, baselines, CME tasks, evaluation
scripts/12..52_*.py        dataset → baselines → trees → CME → uncertainty → CME arrival → CME-aware → seeds → extremes → manifest → ablation → selection → cross-check → deep → ceiling → AIA imagery → AIA cadence → AIA window → figures → reports → verify → completion
docs/CLAIM_LEDGER.md       one row per claim, machine-checked by stage 27
docs/DECISION_LOG.md       append-only decisions (DEC-001 … DEC-087)
data/manifests/            dataset hashes, row counts, model sha256 manifest
results/figures/v2/        32 figures, each PNG + PDF + source CSV
```

## Governance

* A claim without a row in `docs/CLAIM_LEDGER.md` must not appear in any report.
* Decisions are append-only in `docs/DECISION_LOG.md`.
* Geomagnetic indices are excluded by default (DEC-005); ablation only.
* Model selection uses validation only (DEC-006).
* Accuracy is never the headline for imbalanced classification (DEC-010).
* Negative results are reported, not tuned away (DEC-022, DEC-024).

## Environment

Uses the shared Python 3.13 environment; no project `.venv`. See `requirements.txt`.
