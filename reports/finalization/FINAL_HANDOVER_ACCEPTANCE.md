# Final Handover Acceptance (2026-12-11)

## 1. Repository identity and HEAD
`https://github.com/JDevender007/SW-CME.git`, branch `main`.
Baseline at finalization start: `114a1ba`. Closing checkpoint (this report's commit):
cold re-run artefacts + finalization reports, pushed to origin/main.

## 2. Cold rerun outcome
All 38 runnable stages exit=0 (~4.6 h); stages 35–43 excluded by design
(NOT AVAILABLE — corpus absent). Whole-tree compare: DRIFT in 8/652 files, every
cell classified (DEC-103): coronagraph arm evaluable after DEC-088 (intended),
inventory growth, attestation refresh, 1e-15 seed-robustness float noise.
Detail: `COLD_RERUN_FINAL_REPORT.md`.

## 3. Test results
**317 passed, 0 failed** (ruff + mypy clean) — executed in stage 30 twice during
finalization (cold chain + post-wiring cascade), plus standalone `check_all.py` PASS.

## 4. Independent metric verification
- SW 20 cells: recomputed exact (Δ ≤ 7e-15) — pre- and post-cold.
- Deep 177 fits: recomputed exact; checkpoint GPU inference bit-exact (5 archs),
  mm-arm LSTM bit-exact / Transformer ≤2.2e-05. (Phase 4 + stage 59.)
- Occurrence 12 combos, arrival, drag, optional outputs, C2/C3/STEREO arms:
  recomputed/verified from prediction files (FINAL_METRIC_VERIFICATION.md).

## 5. Dataset provenance
OMNI/AIA-daily/CDAW/DONKI/LASCO-C2/C3/STEREO all hash- or header-verified;
LASCO 454 gaps and STEREO 227 gaps characterised (FINAL_DATA_PROVENANCE.md);
AIA 6-hourly manifest intact, files absent (spec ready, approval-gated).

## 6. Model verification
All committed families load and predict; pipelines are NaN-safe; missing files
raise loudly. Deep CPU↔GPU float differences ≤0.034 km/s (documented).

## 7. Reproducibility
635 tracked artefacts at 1e-12 outside the classified drift; per-stage re-runs
identical for stages 12–59 (runnable set); lockfile present. **Not** claimed
reproducible: stages 35–43 (no corpus), full cold `--from 12` as a single command
(never executed end-to-end in one invocation — the cold chain above is the
equivalent staged evidence, with 35–43 excluded).

## 8. Scientific correctness
PASS — audit §12 checks all satisfied in documentation; negatives published;
no causal claims from correlations; conditioning caveats travel with numbers.

## 9. Known limitations
17/20 unreachable cells; Bz ≈ 0 skill at +12h; conformal under-coverage;
calibration regime shift; catalogue halo disagreement (κ≈0.06); display-stretch
coronagraph photometry limits; STEREO event-time arm NOT ESTIMABLE (17/89);
windowed STEREO null (83/89); drag loses to median/LightGBM.

## 10. Remaining approvals
1. AIA 6-hourly re-acquisition (~53 GB) — spec ready, NOT approved/executed.
2. Any C3-only / STEREO +72h / ENLIL follow-ups — assessed, recommended skip/defer.
3. Paper circulation — after supervisor edits.

## 11. Research paper status
PAPER_DRAFT regenerated from artefacts (stage 21): methods define issue times,
results include all probes to stage 62, references generated from
LITERATURE_TABLE.csv (0 invented DOIs). Supervisor-approved for circulation
2026-12-11 (DEC-109).

## 12. Supervisor handover readiness
**READY — SIGNED OFF 2026-12-11 (DEC-109).** All required deliverables exist, verify,
and reproduce (subject to the two classified NOT AVAILABLE items). The supervisor has
reviewed this package, approved the handover and paper circulation (paper header
updated accordingly), and left the AIA re-acquisition decision (item 1 of the
approval gates) separately pending — it was not started.

## Status table
| Area | Status |
|---|---|
| Datasets | PASS (6h corpus NOT AVAILABLE) |
| Solar wind | PASS |
| CME | PASS (evaluated; skill weak by measurement) |
| Deep learning | PASS (mm inference verified; attribution descriptive) |
| Multimodal | WARNING (complete ablations, all negative) |
| Coronagraph | PASS (C2/C3 evaluated null; coverage 86 %) |
| STEREO | WARNING (acquired+verified; event-time NOT ESTIMABLE, windowed null) |
| Leakage | PASS |
| Explainability | WARNING (trees SHAP + IG/Grad-CAM done; attention NOT TESTED) |
| Uncertainty | WARNING (under-coverage disclosed) |
| Benchmarking | PASS |
| Software quality | PASS |
| Reproducibility | PASS (runnable stages; 35–43 NOT AVAILABLE) |
| Documentation | PASS |
| Final testing | PASS (317) |
