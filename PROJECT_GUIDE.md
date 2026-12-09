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
| 46 | `46_coronagraph_features.py` | `data/processed/coronagraph_features.parquet`, `results/exp_33_coronagraph/` (DEC-072) |
| 22 | `22_cme_arrival_v2.py` | `results/exp_10_cme_arrival/` |
| 23 | `23_cme_aware_v2.py` | `results/exp_11_cme_aware/` |
| 24 | `24_seed_robustness_v2.py` | `results/exp_12_seed_robustness/` |
| 25 | `25_extreme_events_v2.py` | `results/exp_13_extreme_events/` |
| 26 | `26_artefact_manifest.py` | `data/manifests/model_manifest.json` |
| 28 | `28_feature_ablation_v2.py` | `results/exp_15_feature_ablation/` |
| 29 | `29_selection_sensitivity_v2.py` | `results/exp_16_selection_sensitivity/` |
| 31 | `31_cdaw_donki_crosscheck.py` | `results/exp_18_cdaw_donki/` (DEC-041) |
| 32 | `32_deep_models_v2.py` | `results/exp_19_deep/` (DEC-040) |
| 34-43 | `34_aia_image_models.py` … `43_aia_channels.py` | `results/exp_21_aia_image/` … `results/exp_30_aia_channels/` (committed; the 6-hourly corpus is no longer on disk) |
| 44 | `44_earth_directed.py` | `results/exp_31_earth_directed/` (DEC-068) |
| 45 | `45_cnn_lstm.py` | `results/exp_32_cnn_lstm/` (DEC-069) |
| 47 | `47_multimodal_thin.py` | `results/exp_34_multimodal_thin/` (DEC-073) |
| 48 | `48_optional_outputs.py` | `results/exp_35_optional_outputs/` (DEC-075) |
| 20 | `20_figures_v2.py` | `results/figures/v2/` |
| 21 | `21_reports_v2.py` | `README.md`, `reports/`, `docs/` |
| 27 | `27_verify_claims.py` | `results/exp_14_claim_verification/` |
| 30 | `30_completion_report_v2.py` | `results/exp_17_completion/`, `reports/PROJECT_COMPLETION_REPORT.md` |

Stages 22-29 and 31-32 execute before 20-21 because the figures and reports read their output; stage 27 then fails if the ledger no longer matches the artefacts, and stage 30 re-derives the completion report from the artefacts and fails if any required check or the test suite is red.

## Data acquisition (not pipeline stages)

| What | Command | Output |
|---|---|---|
| 6-hourly AIA corpus (DEC-037) | `python scripts/download_aia_6h.py --end 2026-01-10` (resumable) | `data/raw/SDO_AIA_Daily_Dataset/raw/SWP_{193,211}_6h/`, `download_manifest_6h.csv` |
| Throttling supervisor | `python scripts/resume_aia_6h.py` (probe, then resume only when bodies flow) | `logs/download_6h_supervisor.log` |
| Download status interface | `python scripts/download_status.py` (or `--watch`, `--json`) | terminal: % complete, items, bytes, rate, elapsed, ETA |

The status view is read-only (manifest + log + file sizes), safe to run while the download is in flight, and reports project-relative paths only. The 6 h files live in their own directories so the daily extractor (`vssc_sw.data.aia._discover()`) never sees them.

## Adding a new experiment

1. Add the hypothesis to `docs/CLAIM_LEDGER.md` Part C with status `PENDING`.
2. If it changes a protocol, add a row to `docs/DECISION_LOG.md`.
3. Write the script under `scripts/` with the next number.
4. Never select on test; never reuse a test split for tuning.

## Where the numbers live

* Machine-readable: `results/exp_XX/*.json`, `*.csv`
* Figures: `results/figures/v2/*.png` (300 DPI) and `.pdf`
* Narrative: `reports/RESEARCH_REPORT.md`, `reports/PAPER_DRAFT.md`
