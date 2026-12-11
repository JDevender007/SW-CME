# Supervisor Handover Checklist — Final Review (2026-12-11)

For the supervisor's sign-off. Every quantitative statement below traces to
`docs/CLAIM_LEDGER.md` (141 claims) and a file in `results/`.

## Read in this order
1. `docs/HANDOVER.md` — deliverables, findings with claim refs, limitations, governance.
2. `reports/RESEARCH_REPORT.md` §4b — negative-findings register (N-17…N-34).
3. `reports/finalization/FINAL_ACCEPTANCE_REPORT.md` — what was executed and verified.
4. `docs/FINAL_RESEARCH_STATUS.md` — master-prompt deliverable map + summary table.
5. `reports/finalization/REPRODUCIBILITY_REPORT.md` — per-stage evidence table.

## Required explanations — present?
| Topic | Paper | Report | Notes |
|---|---|---|---|
| Near-Earth L1 forecasting scope | ✅ | ✅ | OMNI = L1 measurements, stated in Data/Methods |
| CME task definitions | ✅ | ✅ | occurrence/params/Earth-directed/arrival/drag separated |
| Prediction issue times | ✅ (added in finalization) | ✅ (added in finalization) | t = row timestamp; event tasks per-definition |
| Frozen chronological split | ✅ | ✅ | splits.yaml v1 + embargo |
| Leakage prevention | ✅ | ✅ | DEC-005 exclusion; registry lags ≥ 0 (audited) |
| Baselines | ✅ | ✅ | persistence / median / physics / linear |
| Negative findings | ✅ | ✅ | register N-17…N-34 |
| Missing AIA corpus | ✅ | ✅ | stages 35–43 committed-only (DEC-071) |
| Coronagraph limitations | ✅ | ✅ | display-stretch JP2; C2 arm null, C3 arm null |
| STEREO coverage | ✅ | ✅ | event-time NOT ESTIMABLE (17/89); windowed null (83/89) |
| Uncertainty under-coverage | ✅ | ✅ | conformal 0.79–0.89 at nominal 0.90 — disclosed |
| Catalogue disagreement | ✅ (added in finalization) | ✅ | CDAW↔DONKI halo κ=0.059 (DEC-041) |
| Drag model limits | ✅ | ✅ | beats naive physics, loses to median/LightGBM |

## Sign-off items
- [ ] Accept the 17/20 unreachable ceiling as a finding (not a defect to chase).
- [ ] Accept negative multimodal/coronagraph/STEREO results as measured (no adoption).
- [ ] Decide AIA-6h re-acquisition (~53 GB) — spec in `AIA_RECOVERY_PLAN.md`.
- [ ] Decide STEREO +48h/B already measured null — no further STEREO work proposed.
- [ ] Approve commit/push of the finalization changeset (currently uncommitted by design).
- [ ] Approve paper circulation after your edits (draft states not-for-circulation until review).

## Known open items (by design, not oversights)
- Stages 35–43 fresh reproduction: NOT AVAILABLE until corpus re-acquired.
- C3-only arm / STEREO +72h: assessed in `OPTIONAL_EXPERIMENT_DECISIONS.md` — recommended skip.
- Cold re-run: running detached; its compare checkpoint closes Phase 2 of the
  handover prompt (`COLD_RERUN_FINAL_REPORT.md` to be written at completion).
