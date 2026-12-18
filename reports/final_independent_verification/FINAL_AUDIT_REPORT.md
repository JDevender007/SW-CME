# Final Independent Verification Report — VSSC Solar Wind & CME Forecasting

**Audit date:** 2026-12-13  
**Repository HEAD:** `13c1d1f` (`13c1d1f9f97fbdfb75ebafcd8c3f190660e4750a`)  
**Auditor role:** independent verification (read-only; no code/data/results/git changes, no training, no downloads)

## Executive summary

Independent recomputation from saved predictions, raw data and source code (not from
prior reports) confirms the core claims: dataset integrity, causal features, frozen
chronological splits, validation-only selection, all 20 solar-wind cells beating
persistence, and exact metric reproduction (max |ΔMAE| vs reported = 7.1e-15).
CME and multimodal components are honestly negative/null as documented.
Software gates re-run independently: **322 tests passed, ruff clean, mypy clean,
661 tracked artefacts reproduce at tolerance 1e-12** (sole compare diffs: 2 untracked
operational status logs). The prompt dossier's "through Stage 59 / 317 tests /
635 artefacts" is outdated — actual state is Stage 64 / 322 tests / 661 artefacts.

**Overall: CONDITIONAL PASS** — core work valid; unresolved limitations are specific,
documented, and none hidden (stage-43 corpus absent; recovery regeneration drifted
and was restored per DEC-113; conformal under-coverage; weak CME skill).

## Category verdicts

| Category | Verdict |
|---|---|
| Dataset integrity | PASS |
| Data provenance | PASS |
| Temporal alignment | PASS |
| Leakage prevention | PASS |
| Feature engineering | PASS |
| Solar wind prediction | PASS |
| CME occurrence | CONDITIONAL PASS |
| CME parameter prediction | CONDITIONAL PASS |
| CME arrival prediction | CONDITIONAL PASS |
| Multimodal integration | CONDITIONAL PASS |
| Uncertainty estimation | PARTIAL |
| Explainability | PARTIAL |
| Model reproducibility | CONDITIONAL PASS |
| Software quality | PASS |
| Scientific novelty | PARTIAL |
| Research documentation | PARTIAL |
| Final presentation readiness | CONDITIONAL PASS |

## Direct answers

1. **Technically correct?** Yes for the committed solar-wind pipeline and evaluated
   CME/multimodal claims (all recomputed). No critical correctness issue found.
2. **Data pipeline reliable?** Yes — manifest-verified acquisitions, causal build,
   size-validated recovery (45,184/45,776 exact-size, 0 wrong-size).
3. **Evidence of leakage?** None found (see LEAKAGE_AUDIT_REPORT: split ranges
   executed, target spot-check exact 0.0, geomag features absent, selection = val argmin 20/20).
4. **Metrics independently reproducible?** Yes — recomputed from saved predictions
   to 7.1e-15 (MAE); arrival/occurrence recomputations match stored JSONs to 4dp.
5. **Solar-wind models better than persistence?** Yes — 20/20, skill +2.4%…+28.2%.
6. **CME useful predictive skill?** No for occurrence/parameters (chance/climatology-level);
   arrival LightGBM only +2.0% vs train-median (13.47h vs 13.74h, n=89) — not operational.
7. **Multimodal fusion improves performance?** No — every paired comparison null or harmful
   (cadence, resolution, alignment, capacity, FOV, channels, coronagraph, STEREO grid).
8. **Scientific novelty demonstrated?** Partial — systematic causal-evaluation programme and
   negative-result register are the contribution; no new architecture demonstrated superior.
9. **Reproducible on another machine?** Per-stage yes (deterministic kernels, compare tooling,
   lockfile); bit-exact stage 35-42 regeneration from today's JSOC archive no (archive changed,
   DRIFT→restored, DEC-115); stage 43 not currently regenerable (corpus absent).
10. **Ready for supervisor evaluation?** Yes, with limitations section (RESEARCH_LIMITATIONS.md).
11. **Critical remaining issues?** None blocking. Documented: stage-43 corpus absence,
    recovery bit-exactness, conformal under-coverage, weak CME skill.
12. **Before 15 Dec 2026?** Nothing required for submission. Optional hardening: re-download
    7-channel corpus (25.5 GB) and regenerate stage 43; optional one-pass cold run `--from 12`.

## Counts (this audit)

See verification_manifest.json for the machine-readable check list.
