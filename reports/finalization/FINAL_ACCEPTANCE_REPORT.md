# Phase 17 — Final Acceptance Report (2026-12-09)

Rules honoured: no committed result overwritten, frozen split untouched, no test-set
selection anywhere in this finalization (stage 52 paired test reads were
pre-registered in DEC-085 with no adoption), no downloads, **no commit/push**
(changes left in the working tree for supervisor approval per prompt §19/§20).

## Executed verification (this finalization)

| Gate | Result | Evidence |
|---|---|---|
| Full pytest suite | **298 passed, 0 failed** (33 warnings, deprecations only) | stage-30 log; `results/exp_17_completion/pytest_output.txt` |
| Ruff | PASS | `check_all.py` |
| Mypy (`src/vssc_sw`, 47 files) | PASS | `check_all.py` |
| Deep metric recomputation (177 fits) | PASS — max Δ 7.1e-15 | `DEEP_MODEL_INDEPENDENT_VERIFICATION.md` |
| Deep checkpoint inference (5 archs, GPU) | PASS — bit-exact vs saved | same |
| Tree metric recomputation (20 cells) | PASS — max ΔMAE 7.1e-15 | audit probe 2 |
| Occurrence metric recomputation (12 combos) | PASS — exact to 4 dp | `CME_FINAL_EVALUATION.md` |
| Claim ledger verification | PASS — 135/135, 0 drifted | stage 27 |
| Completion gate | PASS — 22/22 checks, 5 documented gaps | stage 30 |
| Whole-tree reproducibility | PASS — 635 tracked artefacts identical pre-finalization; finalization artefacts committed locally in tree | `compare_results.py --tolerance 1e-12` |
| Fresh-clone smoke | PASS with noted artifacts — 284 passed in clean clone (2 junction-path artifacts; gitignored figures regenerate via stage 20) | Phase 13 note |

## Component acceptance

| Area | Status | Remaining |
|---|---|---|
| Datasets (OMNI/AIA-daily/CME) | PASS | — |
| AIA 6-hourly stages 35–43 | NOT AVAILABLE (fresh rerun) | corpus re-acquisition (approval-gated spec written) |
| Coronagraph arm | NOT ESTIMABLE | LASCO test-period acquisition (approval-gated spec written) |
| STEREO | NOT AVAILABLE | defer unless commissioned |
| Solar wind models | PASS | 17-cell ceiling stands (WARNING, documented) |
| Deep learning | PASS (mm-arm inference NOT TESTED) | optional mm inference pass |
| CME tasks | PASS (evaluated; skill near chance by measurement) | drag model needs validated inputs |
| Multimodal | WARNING (complete ablations, all negative; 5-branch NOT ESTIMABLE) | none without new data |
| Leakage/validation | PASS | none |
| Uncertainty | WARNING (conformal under-covers test; calibrator hurts) | regime-robust UQ future work |
| Explainability | WARNING (tree SHAP committed; deep attribution NOT TESTED) | IG/Grad-CAM if commissioned |
| Benchmarking | PASS | none |
| Software quality | PASS | lockfile added; aiapy absent by design |
| Reproducibility | PASS (runnable stages) | AUD-02/03 items above |
| Documentation | PASS | supervisor review |

## Failures found and disposition
No FAIL was found in any executed gate. Two probe-side false alarms were recorded
and resolved with evidence (deep-inference row alignment; DEC-079 pipe escaping,
caught by the integrity test and fixed before commit in the earlier session).

## Outstanding approvals (exact actions, per prompt §20)
1. **AIA 6-hourly re-download** — ≈53 GB, 4–10 h, then validation + stages 35–43 re-run (~14 h). Benefit: fresh reproducibility of AUD-02.
2. **LASCO C2(/C3) test-period frames** — ≈0.13–0.26 GB, <1 h. Benefit: coronagraph arm becomes evaluable.
3. **STEREO event windows** — 5–20 GB + new pipeline. Defer recommended.
4. **Git commit + push of this finalization changeset** — files inventoried in the handover message; no datasets/models/credentials included (all gitignored paths verified unstaged).

**Acceptance recommendation: ACCEPT for supervisor review/handover**, with items 1–3 as explicitly gated future work and item 4 as the immediate approval decision.
