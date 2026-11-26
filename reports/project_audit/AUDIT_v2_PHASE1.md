# PHASE 1 AUDIT — ISW-CME Forecasting System v2

- **Audited:** `E:\VSSC_Project\VSSC_SOLAR_WIND_CME_FORECASTING\` — 12,096 files, 21.59 GB
- **Date:** 2026-11-24
- **Method:** read-only inspection of source, data, models, metrics and logs; metric
  recomputation from saved predictions; live endpoint probes. No file was modified,
  downloaded or trained during the audit.
- **Evidence labels:** `[VERIFIED-CODE]` `[VERIFIED-DATA]` `[VERIFIED-MODEL]`
  `[VERIFIED-RESULT]` `[LITERATURE]` `[INFERRED]` `[ASSUMED]` `[NOT-AVAILABLE]`

## 0. Disclosure — artefacts created before v2 arrived

| Item | State |
|---|---|
| `config/paths.yaml` (+ `tables: results/tables`) | edited |
| `src/vssc_sw/config.py` (registers `tables`) | edited |
| `src/vssc_sw/data/multitarget.py` | new |
| `src/vssc_sw/data/cme_features.py` | new |
| `scripts/10_train_multitarget.py` | new, **executed** |
| `scripts/11_train_cme_aware.py` | new, **never executed** |
| `results/metrics/multitarget/` (24 JSON), `results/tables/multitarget_metrics.csv`, `models/multitarget/` (24), `results/predictions/mt_*` (24) | generated |

These are **not** part of the audited baseline and are recorded in
`docs/DECISION_LOG.md` (DEC-003).

## 1. Preflight answers (§3.2)

| # | Question | Answer | Label |
|---|---|---|---|
| 1 | Free disk | C: 42.0 GB · D: 101.2 GB · E: 147.9 GB (project = 21.59 GB of E:) | `[VERIFIED-DATA]` |
| 2 | Internet to sources | OMNIWeb 200, DONKI 200 (DEMO_KEY), CDAW 200, Richardson–Cane 200, HELCATS 200, CCMC Scoreboard 200, NRL/LASCO 200, aia.lmsal 200, jsoc1 200 · `jsoc.stanford.edu` TLS failure · legacy SWPC `plasma-1-day/2-hour` 404 | `[VERIFIED-DATA]` |
| 3 | Machine | RAM 15.3 GB; Ryzen 7 6800HS 8C/16T; Python 3.13.14; torch 2.11.0+cu128, CUDA 12.8; RTX 3050 Laptop 4096 MiB, driver 617.42; Windows 11 Home | `[VERIFIED-DATA]` |
| 4 | Local solar data | 11,300 FITS = 5,662×193 Å + 5,638×211 Å, 2010-05-13 → 2025-12-31, daily 00:00 UTC, 13.08 GB; CDAW 42,342 CMEs; 623 ICME matches; OMNI 140,496 hourly rows 2010-01-01 → 2026-01-10 | `[VERIFIED-DATA]` |
| 5 | Time budget | not stated by the supervisor | `[NOT-AVAILABLE]` |

Missing packages: `aiapy`, `statsmodels`. `NASA_API_KEY` not set (DEMO_KEY works, rate-limited).

## 2. Dataset inventory

| Dataset | Local state | Coverage | Label |
|---|---|---|---|
| OMNI hourly | `omni_2010_2026_clean.parquet`, 140,496 rows, 24 cols | 2010-01-01 → 2026-01-10 | `[VERIFIED-DATA]` |
| OMNI engineered (legacy) | `omni_{train,val,test}_lag.csv` + parquet, 58 cols | 54,905 / 25,003 / 47,747 | `[VERIFIED-DATA]` |
| SDO/AIA | 11,300 FITS, JSOC daily synoptic, 1024², ~1.16 MB | 2010-05-13 → 2025-12-31, 1/day/channel | `[VERIFIED-DATA]` |
| AIA features | 5,675 dates × 53 cols | median gap 1 d, max gap 9 d | `[VERIFIED-DATA]` |
| CDAW CME | 42,342 events, 100 % CDAW | 1996-01-11 → 2026-07-31 | `[VERIFIED-DATA]` |
| ICME arrivals | 623 matched events, 27 cols | 1996-05-27 → 2026-07-03 | `[VERIFIED-DATA]` |
| DONKI | absent | — | `[NOT-AVAILABLE]` |
| Richardson–Cane raw | absent as a file; used as `event_id=RC…` labels | — | `[INFERRED]` |
| HELCATS, coronagraphs | absent | — | `[NOT-AVAILABLE]` |

## 3. What was verified working

| Check | Result | Label |
|---|---|---|
| Metric reproducibility | recomputed MAE equals claimed for lightgbm 1/3/6 h and persistence (Δ = 0) | `[VERIFIED-RESULT]` |
| Verification harness | 121 checks, 0 failed | `[VERIFIED-RESULT]` |
| pytest | 8/8 pass | `[VERIFIED-CODE]` |
| Chronological order | train < val < test, no overlap, no shuffle | `[VERIFIED-DATA]` |
| Per-horizon target | `y = target_speed_{h}h` (CRIT-1 fix present) | `[VERIFIED-CODE]` |
| Models on disk | 45 files, 7.62 GB | `[VERIFIED-DATA]` |
| Metrics / predictions | 71 metric JSON, 117 prediction tables | `[VERIFIED-DATA]` |
| No project `.venv` | complies with the shared-environment policy | `[VERIFIED-DATA]` |

## 4. Discrepancies

### Tier-1 blocking

| ID | Finding | Severity | Correction |
|---|---|---|---|
| D-01 `[VERIFIED-DATA]` | Embargo is 1 h; max horizon 6 h ⇒ 20 rows carry targets from the next split | Medium | Purge `max(horizon)` rows (DEC-004, implemented in v2) |
| D-02 `[VERIFIED-DATA]` | Kp, Dst, Ap, Ae, Kp×10 used as features (5 of 54) | **High** | Excluded by default (DEC-005); ablation only |
| D-03 `[VERIFIED-RESULT]` | Model selection used test MAE | **High** | Select on validation (DEC-006, implemented) |
| D-04 `[VERIFIED-DATA]` | Only 1/3/6 h horizons | **High** | 1/3/6/12/24 h built |
| D-05 `[VERIFIED-DATA]` | No recurrence / climatology / Ridge / SVR | **High** | Implemented in stage 13 |
| D-06 `[NOT-AVAILABLE]` | No CME occurrence classifier | **High** | Stage 15 |
| D-07 `[NOT-AVAILABLE]` | No CME parameter regression | **High** | Stage 16 |
| D-08 `[VERIFIED-DATA]` | DONKI absent; 100 % CDAW | **High** | Acquisition pending approval |
| D-09 `[VERIFIED-DATA]` | 296/623 arrival labels are `nearest_in_window` heuristics; 5 ambiguous | **High** (Tier 2) | Primary = `catalog_association` (326) |
| D-10 `[NOT-AVAILABLE]` | No claim ledger / decision log / literature table | **High** | Created in Phase 2 |

### Correctness and interpretation

| ID | Finding | Severity | Correction |
|---|---|---|---|
| D-11 `[VERIFIED-DATA]` | Dataset B and C parquet are byte-identical; C has 0 CME columns | **High** (naming) | Renamed semantics (DEC-007) |
| D-12 `[VERIFIED-DATA]` | AIA = one image/day at 00:00 UTC, global + 4×4 block statistics, 7-day merge tolerance | Medium | Stated in every AIA claim |
| D-13 `[VERIFIED-CODE]` | `alignment.align` uses `.bfill()` before τ | Low | v2 alignment uses `ffill` only |
| D-14 `[VERIFIED-DATA]` | Stage 07 crashed at SHAP; `feature_importance.json` absent; 0-byte err log | Medium | Repaired in stage 17 |
| D-15 `[VERIFIED-DATA]` | Raw AIA DN, no degradation correction, `aiapy` missing | Medium (Tier 2) | Pending |
| D-16 `[VERIFIED-DATA]` | 16 failed AIA downloads; 5,676 manifest dates vs 5,675 feature dates | Low | Reported as coverage |
| D-17 `[VERIFIED-DATA]` | `results/figures/` empty | **High** | Stage 20 |
| D-18 `[NOT-AVAILABLE]` | Missing README, guides, requirements, pyproject, .gitignore, reports, configs/splits.yaml | **High** | Created in Phase 2/10 |
| D-19 `[VERIFIED-CODE]` | `PROJECT_OVERVIEW.md` cited a non-existent completion report | Medium | Corrected 2026-11-24 |
| D-20 `[VERIFIED-DATA]` | No git repository | Medium | Pending `git init` |
| D-21 `[VERIFIED-DATA]` | Duplicate codebase `omniweb/` (86 files) | Low–Med | Archived duplicate (DEC-011) |
| D-22 `[VERIFIED-DATA]` | Solar-cycle domain shift 2010–2016 vs 2020–2026 | Medium | Reported as a limitation |
| D-23 `[VERIFIED-RESULT]` | CME arrival test n=21, no CI, no median AE | Medium | To be addressed in Tier 2 |

### Positive verifications

- D-24 `[VERIFIED-RESULT]` headline speed numbers reproduce exactly from saved predictions.
- D-25 `[VERIFIED-DATA]` CME splits are event-level and chronological (95/20/21), no event shared.
- D-26 `[VERIFIED-DATA]` rolling windows are trailing; no centred windows; no duplicate columns.
- D-27 `[VERIFIED-CODE]` legacy metrics are quarantined and documented as invalid.

## 5. Tier-1 readiness at audit time

> **This is a dated snapshot (2026-11-22), kept as the audit record.** It describes what
> existed *before* the v2 build and must not be read as the current state. The current
> state is in `reports/RESEARCH_REPORT.md` §1 and `docs/PROJECT_OVERVIEW.md`.

| Deliverable | Status |
|---|---|
| T1-A audit | ✅ this report |
| T1-B 1–24 h regression with baselines | ⚠️ 3 horizons, 1 of 4 baseline classes |
| T1-C CME catalogues | ⚠️ CDAW only |
| T1-D occurrence | ❌ |
| T1-E parameters | ❌ |
| T1-F uncertainty | ⚠️ solar wind only |
| T1-G literature + repro package | ❌ |

Tier 1 was ≈35 % complete at audit time.
