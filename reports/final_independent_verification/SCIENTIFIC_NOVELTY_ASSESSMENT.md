# Scientific Novelty Assessment

**Audit date:** 2026-12-13  
**Repository HEAD:** `13c1d1f` (`13c1d1f9f97fbdfb75ebafcd8c3f190660e4750a`)  
**Auditor role:** independent verification (read-only; no code/data/results/git changes, no training, no downloads)

## Assessment vs Upendran et al. (2020), "Solar Wind Prediction Using Deep Learning"

Comparator note: Upendran et al. demonstrated deep-learning (LSTM/CNN) solar-wind
prediction from SDO imagery + in-situ inputs. This project does not claim to beat
that work architecturally; its evidence-supported contributions are different in kind:

| Check | Expected | Observed | Status |
|---|---|---|---|
| Demonstrated (evidence-backed) | causal leakage-audited 64-feature formulation; residual-target protocol; validation-only selection over frozen forms; paired block-bootstrap evaluation with materiality floors; systematic negative multimodal programme (cadence/window/resolution/alignment/content/capacity/FOV/channels/coronagraph/STEREO-grid/drag) | exp_02..exp_52 artefacts + DEC register | PASS |
| Demonstrated | reproducibility governance: pre-registered DECs, claim ledger traceability, compare tooling (661 artefacts reproduce at 1e-12), December cold rerun + December-13 recovery with DRIFT→restore protocol | DEC-044/113/115, compare output this audit | PASS |
| Engineering contribution | resumable manifest-verified multi-corpus acquisition (OMNI/AIA daily+6h/LASCO/STEREO) with shard-merge and JSOC-throttle handling; snapshot/restore recovery protocol | downloaders + AIA_RECOVERY_COMPARISON.md | PASS |
| Potential novelty (unproven) | ambient-profile (Carrington-recurrence) drag formulation — beats constant-w physics but not baselines; wavelength gate |B| signal (1 of 4 params, gate failed) | exp_49_drag_profile, exp_30_aia_channels | PARTIAL |
| Unsupported (must not claim) | operational CME forecasting skill; ENLIL/WSA modelling (proxy only, DEC-110); attention-fusion superiority (not built); R²>=0.90 beyond 3 cells (ceiling-proven impossible here) | stage33/48/54-63 summaries | FAIL |

**Exact supported contribution:** a leakage-audited, fully traceable evaluation of what
causal L1 (+ imagery) information can and cannot predict — including a proven accuracy
ceiling (3/20 cells), a complete negative register for imagery/coronagraph/STEREO fusion,
and an uncertainty audit. Novelty is methodological/evaluative, not architectural.
