# MODEL TRAINING (v2)

## Orchestration

```bash
python scripts/run_all_v2.py
```

Each stage is a separate process; a failure leaves earlier artefacts intact. `--only 14` or `--from 15` runs a subset. `--from` resumes at that stage **in execution order** (so `--from 20` regenerates only the figures and reports, and a resume after a failed 24 still reaches them) and accepts labels (`--from 18b`). `--dry-run` prints the plan and runs nothing.

| Order | Stage | Script | Output |
|---|---|---|---|
| 1 | 12 | `12_build_dataset_v2.py` | `data/processed/v2/`, manifest, `MODEL_INPUT_FEATURES.csv` |
| 2 | 13 | `13_baselines_v2.py` | `results/exp_02_baselines/` |
| 3 | 14 | `14_train_trees_v2.py` | `results/exp_03_trees/`, `models/v2/trees/` |
| 4 | 15 | `15_cme_occurrence.py` | `results/exp_04_cme_occurrence/` |
| 5 | 16 | `16_cme_parameters.py` | `results/exp_05_cme_parameters/` |
| 6 | 17 | `17_uncertainty_v2.py` | `results/exp_06_uncertainty/` |
| 7 | 18 | `18_aia_gate.py` | `results/exp_07_aia_gate/` |
| 8 | 18b | `18b_aia_seed_robustness.py` | `seed_robustness*.csv` |
| 9 | 19 | `19_geomag_ablation.py` | `results/exp_08_geomag_ablation/` |
| 9b | 46 | `46_coronagraph_features.py` | `data/processed/coronagraph_features.parquet`, `results/exp_33_coronagraph/` |
| 10 | 22 | `22_cme_arrival_v2.py` | `results/exp_10_cme_arrival/` |
| 11 | 23 | `23_cme_aware_v2.py` | `results/exp_11_cme_aware/` |
| 12 | 24 | `24_seed_robustness_v2.py` | `results/exp_12_seed_robustness/` |
| 13 | 25 | `25_extreme_events_v2.py` | `results/exp_13_extreme_events/` |
| 14 | 26 | `26_artefact_manifest.py` | `data/manifests/model_manifest.json` |
| 15 | 28 | `28_feature_ablation_v2.py` | `results/exp_15_feature_ablation/` |
| 16 | 29 | `29_selection_sensitivity_v2.py` | `results/exp_16_selection_sensitivity/` |
| 17 | 31 | `31_cdaw_donki_crosscheck.py` | `results/exp_18_cdaw_donki/` |
| 18 | 32 | `32_deep_models_v2.py` | `results/exp_19_deep/` |
| 19 | 20 | `20_figures_v2.py` | `results/figures/v2/` |
| 20 | 21 | `21_reports_v2.py` | `README.md`, `reports/`, `docs/` |
| 21 | 27 | `27_verify_claims.py` | `results/exp_14_claim_verification/` |
| 22 | 30 | `30_completion_report_v2.py` | `results/exp_17_completion/`, `reports/PROJECT_COMPLETION_REPORT.md` |

Stages 20-21 run last because they consume every earlier artefact; stage 27 then re-renders the ledger's Part D from the artefacts and fails if the committed file differs, so a stale claim cannot survive a full run. Stage 30 runs after 27 and re-derives the completion report from the artefacts on disk, failing the run if any required check or the test suite is red.

## Splits and embargo

* Train 2010-01-01 → 2016-12-31 (61,368 h)
* Validation 2017-01-01 → 2019-12-31 (26,280 h)
* Test 2020-01-01 → 2026-01-10 (52,848 h)

Chronological, never shuffled. `max(horizon)` rows are purged at every boundary so no target window crosses a split (DEC-004).

## Selection protocol

* Model family, target form and hyperparameters are chosen on validation only (DEC-006).
* The test split is scored once per finalised model.
* No test row chooses a threshold, a calibrator, an interval width or a seed.
* Two exceptions are documented rather than hidden: the CME arrival task has 9 validation events, so its four forms are fixed a priori and all are reported (DEC-027); the CME occurrence threshold is chosen on validation by maximum F1.

## Seeds

* Primary seed 42 for every fit.
* Seeds 7 and 2024 re-fit the 20 selected models (`exp_12`) and the AIA gate (`exp_07`), so no headline rests on one seed (DEC-025, DEC-028).

## Determinism

Every fit is seeded; the dataset build is deterministic; the manifest in `data/manifests/` records the sha256 of each split. Artefact hashes are in `data/manifests/model_manifest.json` (stage 26).
