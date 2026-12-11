# One-Time Verification Report — Master Verification Prompt (2026-12-11)

Executed fresh against HEAD `c35837e` (working tree clean at start). Read-only probes;
no artefact was modified by the verification itself. Companion dossier:
`Desktop/VSSC_Project_Complete_Dossier.md`.

## 1. Repository state — PASS
- `main` synced with origin at `c35837e`; clean tree.
- `check_all.py`: **ruff PASS · mypy PASS · 317+ tests PASS** (322 at last stage-30 gate; fresh run this session PASS).
- Whole-tree `compare_results.py --tolerance 1e-12`: **REPRODUCES — 659 tracked artefacts identical**.
- Doc counts: DECISION_LOG 112 decisions (DEC-001…112), CLAIM_LEDGER 153 rows / 141 generated claims verified 141/141 (stage 27), 32 figures indexed.

## 2. Datasets — PASS (one NOT AVAILABLE item)
- **OMNI:** 140,496 rows, 2010-01-01→2026-01-10, 0 duplicates, 0 gaps >1 h; NaN 0.25–1.01 % by core variable; physical ranges (Vsw 240–1092 km/s). PASS.
- **AIA daily 193/211:** 11,315 manifest rows (11,299 verified); cache 5,625 days re-verified vs raw FITS (corr 0.99999996). PASS (float16 effect ≤0.05 DN, immaterial).
- **AIA 6-hourly:** manifest intact (45,776 rows; 45,263 verified at acquisition; 51.40 GiB expected) but **files absent → NOT AVAILABLE** for fresh execution (spec: `AIA_RECOVERY_PLAN.md`).
- **CDAW:** 42,342 events, 0 duplicate IDs. **DONKI:** 9,003 records, cross-check only (halo κ=0.059 — disagreement documented, neither treated as truth). PASS with caveat.
- **LASCO C2/C3:** 11,708 daily targets → 11,254 verified + 454 gaps; **all 11,254 SHA-256 re-verified, 0 problems**. PASS.
- **STEREO COR1/COR2 (A+B event windows):** 2,350 targets → 2,123 verified + 227 gap; all hash-verified, 0 duplicate image_ids per instrument. PASS.

## 3. Preprocessing & leakage — PASS
- 64 causal features (10 instantaneous + 24 lags + 24 rolling + 6 calendar); registry 69 rows,
  **0 negative availability lags**; 0 duplicate features; **0 geomagnetic columns** (DEC-005).
- Splits strictly chronological/disjoint with embargo: train 61,368 (…2016-12-31) ·
  val 26,280 (2017–2019) · test 52,848 (2020→2026-01-10).
- Empirical alignment: 2,000 sampled test targets equal OMNI(t+6h) exactly (**0 mismatches**).
- Imputation/scaling fitted on train only (deep assemble_arm + per-fit pipelines); deep
  windows hourly-regular within split frames (no boundary crossing by construction).

## 4. Solar-wind models — PASS (independently recomputed)
All 20 committed cells recomputed from saved predictions this session:
**max |ΔMAE| = 7.1e-15, max |ΔR²| = 1.1e-16** vs artefacts.
Headline: Vsw+1h MAE 8.401 km/s R² 0.9825 ★; Vsw+3h 0.9464 ★; |B|+1h 0.9326 ★;
Bz+24h R² −0.0287. All 20 beat persistence. Deep: 177 fits catalogued; sample
recompute (LSTM/CNN-LSTM/Transformer-mm) matches; full 177-fit recomputation and
checkpoint GPU inference bit-exactness were executed in Phase 4 (5/5 archs).

## 5. CME models — PASS (evaluated; skill weak by measurement)
- Occurrence: recomputed exact (halo-24h logistic PR 0.4219/ROC 0.5601; any-24h
  LightGBM PR 0.9632/ROC 0.6226 vs artefacts). ROC 0.54–0.71 ≈ chance from L1.
- Parameters: R² < 0 all targets (n=9,747). Earth-directed: forecast PR 0.1087 vs
  base 0.0913; nowcast 0.5040. Arrival: LightGBM MAE 13.47 h (56 % ≤ ±12 h, n=89);
  drag baseline 21.28 h (beats naive physics, loses to median/LightGBM);
  profile-drag 18.78 h (improves drag, still trails median).
- Optional outputs: arrival speed median 83.82 km/s unbeaten (physics 1,197.57 km/s);
  disturbance ROC 0.451–0.493, worse-calibrated than climatology — both NOT SKILFUL.

## 6. Multimodal — PASS as evaluated (all fusions null/negative)
Stage 52 complete ablations: image-only arms trail OMNI by ~1.1 MAE; OMNI+AIA hurts
20/20 both forms; full union helps 0/40 form-cells. C2 arm (77/89): LightGBM Δ +0.23 h
n.s., ridge −6.95 h. C3 arm (76/89): Δ +0.74 h n.s. STEREO: event-time NOT ESTIMABLE
(17/89), windowed @+24h null (83/89), @+48h null (80/89), B-headline NOT ESTIMABLE
(0/89 test, pre-registered). No attention/five-branch model was built or claimed.

## 7. Prediction pipeline & artifacts — PASS (sampled, executed)
- End-to-end load+predict executed for tree models (finite, correct residuals) and
  deep checkpoints (5 archs, GPU bit-exact; CPU within float noise).
- All-NaN row → finite prediction (imputation); missing model file → FileNotFoundError;
  corrupt FITS → OSError/ValueError (hardening tests). No GUI/dashboard exists (by design).
- Inference (RTX 3050): trees ≤171k rows/s batch-4096 (RF single-row ~95 ms);
  deep batch-4096 18–363 ms, peak VRAM ≤211 MB, RAM ≤3.1 GB.

## 8. Scientific correctness — PASS
OMNI treated as near-Earth L1 measurement; CME onset/first-appearance/arrival kept
distinct; plane-of-sky speed never equated with radial speed (stage-48 physics failure
measured and labelled diagnostic); AIA never claimed as arrival-time evidence;
arrival≠storm conditioning stated with every disturbance number; Bz limits stated;
no causal claims from importance/attribution; references generated from
LITERATURE_TABLE.csv (0 invented DOIs).

## 9. Issue register (open items only)
| ID | Issue | Severity | Status |
|---|---|---|---|
| AUD-02 | Stages 35–43 not freshly reproducible (6h corpus absent) | HIGH provenance | NOT AVAILABLE — recovery spec ready, approval-gated |
| AUD-03 | Coronagraph coverage was 0/89 | — | **RESOLVED** by DEC-088 acquisition (77/89; arm evaluated null) |
| AUD-04 | STEREO-B coverage ends 2014 | MEDIUM | inherent; B-headline NOT ESTIMABLE on test (pre-registered) |
| AUD-05 | No attention/five-branch multimodal | MEDIUM scope | assessed NOT ESTIMABLE on frozen data (DEC-085) |
| AUD-06 | Dependency floors in pyproject | MEDIUM | mitigated by requirements.lock.txt (exact freeze) |
| AUD-01/07/08/09/10 | float16 cache (immaterial) · legacy frozen code · mm inference now verified · latency bench done · empty init/logs | LOW/TRIVIAL | closed or documented |

## 10. Final status
| Area | Status |
|---|---|
| Datasets | PASS (AIA-6h NOT AVAILABLE) |
| Solar wind | PASS |
| CME | PASS (evaluated; weak skill by measurement) |
| Deep learning | PASS |
| Multimodal | PASS as evaluated (all null — honestly reported) |
| Coronagraph | PASS (C2/C3 complete, arms evaluated null) |
| STEREO | PASS acquisition; WARNING event-time NOT ESTIMABLE / windowed null |
| Leakage | PASS |
| Explainability | WARNING (deep attribution descriptive only) |
| Uncertainty | WARNING (conformal under-covers; calibrator hurts — disclosed) |
| Benchmarking | PASS |
| Software quality | PASS (317+ tests, lockfile) |
| Reproducibility | PASS for all runnable stages (659 artefacts; cold chain exit=0 ×38) |
| Documentation | PASS |
| Final testing | PASS |

**Overall: PASS.** The project is technically functional end-to-end (raw → prediction),
leakage-controlled, independently recomputed, and reproducible for every stage whose
inputs exist. The two classified exceptions — AIA 6-hourly corpus (NOT AVAILABLE,
approval-gated recovery spec ready) and STEREO-B test coverage (NOT ESTIMABLE by
spacecraft contact loss) — are documented limitations, not hidden failures.
