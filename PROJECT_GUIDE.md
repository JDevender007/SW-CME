# PROJECT GUIDE

## Pipeline stages

| Stage | Script | Output |
|---|---|---|
| 12 | `12_build_dataset_v2.py` | `data/processed/v2/`, manifests, `MODEL_INPUT_FEATURES.csv` |
| 13 | `13_baselines_v2.py` | `results/exp_02_baselines/` |
| 14 | `14_train_trees_v2.py` | `results/exp_03_trees/` |
| 15 | `15_cme_occurrence.py` | `results/exp_04_cme_occurrence/` |
| 16 | `16_cme_parameters.py` | `results/exp_05_cme_parameters/` |
| 17 | `17_uncertainty_v2.py` | `results/exp_06_uncertainty/` |
| 18 | `18_aia_gate.py` | `results/exp_07_aia_gate/` |
| 18b | `18b_aia_seed_robustness.py` | `results/exp_07_aia_gate/seed_robustness*.csv` |
| 19 | `19_geomag_ablation.py` | `results/exp_08_geomag_ablation/` |
| 22 | `22_cme_arrival_v2.py` | `results/exp_10_cme_arrival/` |
| 23 | `23_cme_aware_v2.py` | `results/exp_11_cme_aware/` |
| 24 | `24_seed_robustness_v2.py` | `results/exp_12_seed_robustness/` |
| 25 | `25_extreme_events_v2.py` | `results/exp_13_extreme_events/` |
| 26 | `26_artefact_manifest.py` | `data/manifests/model_manifest.json` |
| 28 | `28_feature_ablation_v2.py` | `results/exp_15_feature_ablation/` |
| 29 | `29_selection_sensitivity_v2.py` | `results/exp_16_selection_sensitivity/` |
| 20 | `20_figures_v2.py` | `results/figures/v2/` |
| 21 | `21_reports_v2.py` | `README.md`, `reports/`, `docs/` |
| 27 | `27_verify_claims.py` | `results/exp_14_claim_verification/` |

Stages 22-29 execute before 20-21 because the figures and reports read their output; stage 27 runs last and fails if the ledger no longer matches the artefacts.

## Adding a new experiment

1. Add the hypothesis to `docs/CLAIM_LEDGER.md` Part C with status `PENDING`.
2. If it changes a protocol, add a row to `docs/DECISION_LOG.md`.
3. Write the script under `scripts/` with the next number.
4. Never select on test; never reuse a test split for tuning.

## Where the numbers live

* Machine-readable: `results/exp_XX/*.json`, `*.csv`
* Figures: `results/figures/v2/*.png` (300 DPI) and `.pdf`
* Narrative: `reports/RESEARCH_REPORT.md`, `reports/PAPER_DRAFT.md`
