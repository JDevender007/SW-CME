# Research Limitations

**Audit date:** 2026-12-13  
**Repository HEAD:** `13c1d1f` (`13c1d1f9f97fbdfb75ebafcd8c3f190660e4750a`)  
**Auditor role:** independent verification (read-only; no code/data/results/git changes, no training, no downloads)

## Scientific limitations (required discussion, each evidence-backed)

1. **Weak CME occurrence from L1:** halo ROC-AUC 0.536-0.554 (chance) at 6/12/24h;
   any-CME PR-AUC is prevalence-driven (base rate 0.947@24h). No advance-warning claim.
2. **Poor CME parameter regression:** speed/width/PA R² ≤ 0 vs climatology (exp_05 verified).
3. **Limited arrival skill:** LightGBM 13.47h vs train-median 13.74h (+2.0%, R²=0.011, n=89);
   physics baseline 29.01h. Not operational.
4. **Negative/null multimodal results:** every paired imagery/coronagraph/STEREO comparison
   null or harmful (MULTIMODAL_VERIFICATION_REPORT) — reported, not hidden.
5. **AIA 6-hourly reproducibility:** recovery corpus frame set differs from the original
   acquisition (22,501 vs 22,540 frames; gaps 592 vs 513); regenerated cells drifted beyond
   1e-12 and committed artefacts were restored (DEC-113/115). Bit-exact regeneration from
   today's JSOC archive is not demonstrated for stages 35-42.
6. **Seven-channel reproducibility:** DEC-064 corpus absent from disk; stage 43 stands on
   committed December artefacts + December cold rerun (DEC-115 exception). Restorable by
   re-download (28,319 files, 25.5 GB) if ever required.
7. **Coronagraph coverage gaps:** C2 primary test coverage 77/89; STEREO event-time 17/89
   (not estimable), B-headline 0 covered (spacecraft lost 2014-09-27); windowed joins
   estimable but null. Coverage-driven selection effects are tabulated per stage.
8. **Uncertainty under-coverage:** 90% conformal intervals under-cover on test at all
   horizons (stage 17); probability calibration fitted on validation does not transfer.
9. **Catalogue disagreement:** CDAW/DONKI label noise propagates into CME targets;
   cross-catalogue matching (stage 31) quantifies but cannot remove it.
10. **Accuracy ceiling:** 17/20 regression cells provably cannot reach R² 0.90 from causal
    L1 inputs (stage 33); capacity probes (stages 50/64) confirm information, not model
    size, is the binding constraint.
11. **No ENLIL/WSA:** true heliospheric modelling unavailable in this environment (DEC-110);
    Carrington-recurrence profile drag is a labelled proxy, not ENLIL.
