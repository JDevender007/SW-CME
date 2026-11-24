# DECISION LOG

Append-only. Never overwrite a decision; supersede it with a new row and keep the history (§0.4).

| ID | Date | Decision | Reason | Alternatives considered | Approved by |
|---|---|---|---|---|---|
| DEC-001 | 2026-11-24 | Adopt **v2 master prompt** as the governing protocol; v1 is superseded | User supplied v2 | Continue under v1 | Supervisor |
| DEC-002 | 2026-11-24 | Keep `src/vssc_sw/` as the canonical package instead of renaming to `src/isw_cme/` | Renaming 12k files would break 8 passing tests, 45 models and 121 verification checks; §18 permits adaptation | Full rename; parallel namespace | Pending |
| DEC-003 | 2026-11-24 | Record the pre-v2 artifacts created before v2 arrived (§0 disclosure): `multitarget.py`, `cme_features.py`, `scripts/10_*`, `scripts/11_*` (unrun), `results/metrics/multitarget/`, `models/multitarget/`, `results/tables/multitarget_metrics.csv` | They exist on disk and must not be silently treated as audited baseline | Delete them; keep and ratify | Pending |
| DEC-004 | 2026-11-24 | Purge `max(horizon)` rows at every split boundary | Audit D-01: a 1 h gap let 20 targets cross into the next split | Keep 1 h gap | This log |
| DEC-005 | 2026-11-24 | Exclude geomagnetic indices (Kp, Dst, Ap, Ae, Kp×10) from the default feature set; keep them only in `exp_geomag_ablation` | §5.1 leakage/revision rule; audit D-02 (5 of 54 features) | Keep as features and document lag | This log |
| DEC-006 | 2026-11-24 | Select models on **validation** only; evaluate test once per finalised model | §12.2; audit D-03 (LightGBM was chosen by test MAE) | Keep test-based selection | This log |
| DEC-007 | 2026-11-24 | Rename dataset semantics to A = OMNI, B = AIA, C = OMNI+AIA; state B≡C | Audit D-11 (byte-identical tables, 0 CME columns) | Keep old names and add a footnote | This log |
| DEC-008 | 2026-11-24 | Primary CME labels = documented `catalog_association` (326); heuristic `nearest_in_window` used only as a sensitivity analysis | Audit D-09: 296/623 labels are geometric heuristics | Keep all 623 as primary | Pending |
| DEC-009 | 2026-11-24 | **AIA cadence gate**: evaluate the existing 24 h imagery on +24/48/72/96 h first; download 6 h (52.8 GB) only if that evaluation fails | Supervisor instruction | Download 6 h immediately; download 3 h | Supervisor |
| DEC-010 | 2026-11-24 | **Accuracy policy**: no fabricated performance targets. Every model is tuned to its best honest score; every table reports the metric, the gap to 98 %, and the physical reason. CME occurrence reports PR-AUC and calibration, never accuracy alone | 98 % R² is unattainable for Bz/CME without leakage; §22.1, §22.12, §22.17 | Promise 98 % (rejected: would require leakage) | Supervisor |
| DEC-011 | 2026-11-24 | Root pipeline is canonical; `omniweb/` is frozen as an archived duplicate | Audit D-21: 86 mirrored files risk divergence | Delete the package; make it canonical | This log |
| DEC-012 | 2026-11-24 | Acquire DONKI with `DEMO_KEY` and request pacing; escalate to a real key if the daily quota blocks the pull | Audit D-08 (DONKI absent); DEMO_KEY allows 30/h, 50/day | Skip DONKI; request key first | This log |
| DEC-013 | 2026-11-24 | `docs/CLAIM_LEDGER.md` and this log are created before any new result is written | §0.3, §0.4 | Create them at the end | This log |
| DEC-014 | 2026-11-24 | Default feature set = 64 causal features (9 instantaneous drivers, 24 lags, 24 trailing moments, 6 calendar), built from the cleaned OMNI table rather than the legacy lag CSVs | Legacy CSVs embed the geomagnetic indices and drop rows with missing features; rebuilding gives one consistent contract | Reuse the legacy 54-column set | This log |
| DEC-015 | 2026-11-24 | SVR is trained on a 12,000-row subsample with a standardised target | RBF SVR is O(n²); an unscaled target with epsilon=0.1 underfits Vsw by ~2×. Both are disclosed in the model tables | Full-sample SVR (hours per fit); drop SVR | This log |
| DEC-016 | 2026-11-24 | AIA is accepted only if the paired block bootstrap shows a significant gain at ≥2 of +24/48/72/96 h | Pre-registered gate, prevents "it looked better" decisions | Accept AIA on a single horizon | This log |
| DEC-017 | 2026-11-24 | CME parameter regression is framed as an **attribution baseline**, not an operational nowcast, because no coronagraph imagery is held | Without LASCO/COR imagery the physically relevant input is absent; the framing prevents overclaiming | Present it as a nowcast | This log |
| DEC-018 | 2026-11-24 | v2 artefacts live under `results/exp_XX/`, `data/processed/v2/`, `models/v2/`, and are never written over v1 artefacts | Preserves the audited baseline and its 121 verification checks | Overwrite v1 | This log |
| DEC-019 | 2026-11-24 | v2 persistence MAE (8.617) differs from the v1 value (8.483) because v2 keeps rows with missing drivers | Different row population; the two must never be quoted in the same comparison | Force identical rows | This log |

## Corrections queue (documentation defects to fix in Phase 8)

| Item | Defect | Fix |
|---|---|---|
| COR-01 | `docs/PROJECT_OVERVIEW.md` says "Status: complete (see `reports/PROJECT_COMPLETION_REPORT.md`)" — that file does not exist | Rewrite the status line after Phase 8 produces verified reports |
| COR-02 | `docs/MODEL_EVALUATION.md` cites the same missing report | Same |
| COR-03 | Dataset B/C naming implies distinct datasets | Apply DEC-007 |
| COR-04 | `alignment.align` uses `.bfill()` before computing τ (audit D-13) | Use `ffill()` only, in Phase 4 |
