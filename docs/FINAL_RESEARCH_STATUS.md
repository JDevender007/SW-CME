# Final Research Status — Master Execution (2026-12-09)

Outcome of the master finalization prompt (phases executed in order, read-only first,
no downloads, no commit/push without approval — changes are in the working tree for
supervisor review).

## Summary table

| Area | Status | Evidence | Remaining work |
|---|---|---|---|
| Datasets | PASS (with availability limits) | `reports/finalization/DATA_QUALITY_AND_ALIGNMENT.md`, `DATASET_RECOVERY_AND_ACQUISITION_SPEC.md` | AIA-6h + LASCO re-acquisition (approval-gated) |
| Solar wind | PASS | `SOLAR_WIND_FINAL_EVALUATION.md`; 20-cell metrics recomputed exact | none required |
| CME | PASS (evaluated, largely negative) | `CME_FINAL_EVALUATION.md` | drag model needs validated inputs |
| Deep learning | PASS | `DEEP_MODEL_INDEPENDENT_VERIFICATION.md` (177/177 fits recomputed; 5/5 archs checkpoint-exact on GPU) | mm-arm checkpoint inference NOT TESTED |
| Multimodal | WARNING (complete, negative) | `MULTIMODAL_FINAL_EVALUATION.md` (stage 52: no arm helps) | five-branch NOT ESTIMABLE on frozen data |
| Coronagraph | NOT ESTIMABLE | coverage 0/89 recomputed; manifest in `reports/finalization/` | frame acquisition (approval-gated) |
| Leakage | PASS | `LEAKAGE_AND_VALIDATION_AUDIT.md` + `feature_availability_table.csv` | none |
| Explainability | WARNING | `UNCERTAINTY_AND_EXPLAINABILITY.md` (SHAP committed for trees; modality ablation as branch evidence) | deep attribution NOT TESTED |
| Uncertainty | WARNING | conformal 90% → test 0.79–0.89 coverage; calibrator hurts on test (both disclosed) | regime-robust UQ is future work |
| Benchmarking | PASS | `INFERENCE_BENCHMARK.md` (RTX 3050; peak VRAM ≤211 MB) | none |
| Software quality | PASS | `SOFTWARE_QUALITY_REPORT.md`, `requirements.lock.txt`, hardening tests | none |
| Reproducibility | PASS (with AUD-02/03 limits) | `REPRODUCIBILITY_REPORT.md`; 635 artefacts reproduce | stages 35–43 need corpus |
| Documentation | PASS | 32 figures, §2.18–2.21 added, this file, `docs/LIMITATIONS.md` | supervisor review |
| Final testing | PASS | stage-30 gate + `check_all.py` (see FINAL_ACCEPTANCE_REPORT) | none |

## Deliverables created by this finalization
- `reports/finalization/INITIAL_REPOSITORY_STATE.md`
- `reports/finalization/DEEP_MODEL_INDEPENDENT_VERIFICATION.md`
- `reports/finalization/DATASET_RECOVERY_AND_ACQUISITION_SPEC.md` (+ `coronagraph_test_events_manifest.csv`)
- `reports/finalization/DATA_QUALITY_AND_ALIGNMENT.md`
- `reports/finalization/LEAKAGE_AND_VALIDATION_AUDIT.md` (+ `feature_availability_table.csv`)
- `reports/finalization/SOLAR_WIND_FINAL_EVALUATION.md`
- `reports/finalization/CME_FINAL_EVALUATION.md`
- `reports/finalization/MULTIMODAL_FINAL_EVALUATION.md`
- `reports/finalization/UNCERTAINTY_AND_EXPLAINABILITY.md`
- `reports/finalization/INFERENCE_BENCHMARK.md`
- `reports/finalization/SOFTWARE_QUALITY_REPORT.md` (+ `requirements.lock.txt` at repo root)
- `reports/finalization/REPRODUCIBILITY_REPORT.md`
- `reports/finalization/FINAL_ACCEPTANCE_REPORT.md`
- Stage 52 multimodal ablations (`exp_39_multimodal_ablations/`), figures 27–32,
  hardening tests (`tests/test_v2_finalization_hardening.py`), ablation tests
  (`tests/test_v2_multimodal_ablations.py`), DEC-085…087.

## Reproduce
```
pip install -e .[dev]            # or restore from requirements.lock.txt
python scripts/run_all_v2.py --only 52   # multimodal ablations (~41 min)
python scripts/run_all_v2.py --only 20   # figures (32)
python scripts/check_all.py              # ruff + mypy + pytest
python scripts/compare_results.py --tolerance 1e-12
```

## Approval gates outstanding
1. AIA 6-hourly re-acquisition (~53 GB, 4–10 h) — spec in DATASET_RECOVERY…md.
2. LASCO C2(/C3) test-period frames (~0.13–0.26 GB, <1 h).
3. STEREO event windows (defer recommended).
4. Git commit/push of the finalization changeset (this prompt §19/§20).
