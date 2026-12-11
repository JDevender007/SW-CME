# TODO — VSSC Solar Wind / CME project specification

_Authority: user instruction of 2026-12-08 (MASTER PROJECT PROMPT v2), superseding the
2026-12-07 audit plan. **Hard deadline: 2026-12-15.** Baseline commit `4158778`._

_The superseded audit — its rows `N-01`…`N-10` and steps `S-01`…`S-16`, with the evidence
for everything described below — is preserved unchanged at
`archive/specs/TODO_2026-12-07_audit.md`. Historical citations in `DECISION_LOG.md` that
say "row N-0x of `docs/TODO.md`" refer to that archived file. Nothing in it was deleted._

---

## 0. Baseline (verified 2026-12-08, commit `4158778`)

| Gate | Result |
|---|---|
| `pytest tests` | **233 passed**, 0 failed |
| `ruff` / `mypy` | clean / clean (41 source files) |
| Completion attestations | **22/22 pass**, 0 undocumented gaps |
| Claim ledger | **126 of 126** rows verified against artefacts |
| Decision log | 72 decisions, sequential ids |
| `check_all` | green |
| Frozen evidence | `archive/`, `reports/project_audit/` untouched |

Data: 13.5 GiB in `data/`, 25.3 GiB in `models/` (164+ model files, sha256 manifest),
0.8 GiB in `results/`. Free space 162 GB.

---

## 1. Objective

A complete, tested, reproducible Python research repository that forecasts solar wind and
characterises CMEs from raw observations to evaluated predictions, with an honest account
of what the data supports. A paper draft is desirable, not a completion condition.

Deliverable priority, in order: (1) correct data processing, (2) reliable prediction
pipeline, (3) valid evaluation, (4) reproducible artefacts, (5) research report.

---

## 2. Scope decisions (agreed with the user, 2026-12-08)

| ID | Decision | Consequence |
|---|---|---|
| D-01 | R² ≥ 0.90 is an **aspiration**, met by **3 of 20** cells (Vsw 1 h 0.983, Vsw 3 h 0.946, Bmag 1 h 0.933). The other 17 are reported as proven unreachable at 0.90 with the current inputs. 98 % is a stretch goal only. | No manipulation of splits, labels or metrics. Ceiling analysis (`results/exp_20_ceiling/`) is the evidence. |
| D-02 | **Thin** multimodal only: OMNI + AIA 193 Å + AIA 211 Å, feature-level fusion, existing verified image embeddings. No five-head attention architecture. | Stage 47 reuses `data/processed/aia_images_64.npz`. |
| D-03 | Coronagraph: **NOT ESTIMABLE** for the arrival task (0 of 89 primary test events have a frame before eruption; corpus ends 2020-10-07). | No further download. Claims C-161/C-162 record the negative. |
| D-04 | Optional outputs (disturbance expectation, arrival speed) are non-blocking and only produced where labels and validation support evaluation. | Absence is documented, never simulated. |
| D-05 | AIA stages 35–43 stay **previously committed**: their 6-hourly corpus was deleted by the 07.12 retention policy, so they cannot be re-run. | Metrics, configs and logs preserved; no fresh-reproduction claim; no fabricated replacement. |
| D-06 | **No bulk downloads** before 15.12. A small essential fetch is allowed only if a required component cannot proceed otherwise. | Coronagraph pull stays stopped at 3,751 frames. |
| D-07 | `DECISION_LOG.md`, `CLAIM_LEDGER.md` and `archive/` are preserved; 126 audited claims are reused, never re-derived. New decisions/claims append. | Audit trail survives the scope change. |
| D-08 | One controlled CMD window; no simultaneous heavy training; GPU/disk monitored; commit and push at each verified green milestone. | `scripts/window_runner.ps1` remains the runner. |

---

## 3. Data inventory (on disk, no acquisition planned)

| Dataset | Location | State | Evidence |
|---|---|---|---|
| OMNIWeb raw + clean | `omniweb/`, `data/raw/.../Omniweb/`, `data/processed/v2/ds_core_*.parquet` | 140,496 hourly rows, UTC, deduplicated | stage 12 quality report |
| SDO/AIA 193 Å + 211 Å (daily) | `E:\VSSC_Project\AIA 193 & 211\SDO_AIA_Daily_Dataset\raw\SWP_193`, `SWP_211` | 5,662 + 5,638 FITS; 5,625 aligned daily frames cached | `data/processed/aia_images_64.npz` (83.8 MB) |
| SDO/AIA 6-hourly + 5 extra channels | deleted 07.12 (retention policy) | **not available** | stages 35–43 committed only |
| CME catalogues | `data/raw/cme/`, `data/raw/donki/` | 42,342 CDAW rows, 9,003 DONKI records, 623 documented matches | DEC-039, DEC-041 |
| Coronagraph LASCO C2 | `data/raw/coronagraph/` | 3,751 frames, 2010-01-01 → 2020-10-07 | DEC-070, DEC-072 |
| Trained models | `models/` | 25.3 GiB, sha256 manifest | stage 26 |

---

## 4. Frozen configurations (do not change)

- Split: train → 2016, validation 2017–2019, test 2020 → **2026-01-10**.
- Model selection: validation MAE / PR-AUC only; test read once per experiment (DEC-006).
- Classification threshold: fixed on validation by maximum F1, then frozen (stage 15 rule).
- Feature sets, hyperparameters and seeds of committed experiments.
- Staged execution order in `scripts/run_all_v2.py` (stage 46 before stage 22).

Any change requires a separate pre-registered experiment and must not replace a committed
result.

---

## 5. What is already complete (mapped to the master prompt)

| Prompt section | Requirement | State |
|---|---|---|
| §3 A–D | OMNI, AIA 193/211, CME catalogues | complete |
| §3 E | Coronagraph | acquired to 2020-10 only; **not estimable** for the test split (D-03) |
| §4 | AIA Stage 1 daily (1/day/wavelength) | complete, committed (DEC-049) |
| §4 | AIA Stage 2 six-hourly (4/day/wavelength) | complete, committed (5,625 → 22,540 frames); corpus now deleted |
| §4 | AIA Stage 3 daily-vs-six-hourly comparison | complete, committed: `results/exp_22_aia_cadence/` |
| §5 | OMNI preprocessing, lags, rolling stats, UTC, ranges, sequences | complete |
| §5 | Rate-of-change features | **not built** (W-06, optional) |
| §5 | AIA destruct/reduce/align/sequence/CNN embeddings | complete (stages 34–43) |
| §5 | CME read/standardise/match/label | complete |
| §6 | Alignment, causality, leakage prevention | complete (12 checks, stage 12) |
| §7 | Vsw 1/3/6/12/24 h; Np; Bz | complete (20 cells) |
| §7 | Persistence, RF, XGBoost, LightGBM, LSTM, GRU, TCN, CNN-LSTM, Transformer | complete (DEC-040, DEC-069) |
| §8 A | CME occurrence 6/12/24 h | complete |
| §8 B | CME speed, width, PA + classification | complete (negative: R² < 0) |
| §8 C | Earth-directed classification | complete (DEC-068) |
| §8 D | Arrival time (physical vs ML) | complete (89 events); arrival speed built and **not skilful** (stage 48, DEC-076) |
| §9 | Multimodal OMNI+AIA fusion | conv fusion committed (DEC-048); like-for-like tree fusion complete and negative (stage 47, DEC-073/074) |
| §10 | Training, checkpoints, scalers, logs, seeds | complete |
| §11 | Frozen split, leakage prevention | complete |
| §12 | All required metrics | complete (accuracy/confusion/MedAE at DEC-068) |
| §14 | AIA committed-only status | documented (D-05) |
| §15 | Optional outputs | both estimable (labels exist) and both **not skilful**: arrival speed and CME-associated disturbance (stage 48, DEC-076) |
| §17 | End-to-end workflow | complete as a chain (`run_all_v2.py`) |
| §18 | 22 deliverables | 20 present + 2 optional built; both optional outputs estimable but not skilful (DEC-076) |

---

## 6. Remaining work

| # | Work | Due | State |
|---|---|---|---|
| W-01 | Baseline: fix the 3 red tests, green gate, commit + push `4158778` | 08.12 | **done** |
| W-02 | Freeze this spec, archive the superseded plan, record the scope decision | 08.12 | **done** |
| W-03 | Stage 47 **thin multimodal**: OMNI 64 features + AIA 193/211 reduced grid, ridge/LightGBM, 20 cells, identical rows for both arms, validation selection, paired test delta vs OMNI-only; reuse `aia_images_64.npz` | 09–10.12 | **done** (DEC-073/074; 40/40 paired deltas negative, all intervals exclude zero) |
| W-04 | Optional outputs, only if supported: arrival speed from propagation geometry; CME-associated disturbance (needs labels — expected NOT SUPPORTED) | 11.12 | **done** (DEC-075/076; both estimable, both not skilful, published as negative findings) |
| W-05 | Evaluation refresh: multimodal rows in the comparison tables; actual-vs-predicted and residual figures; `figure_index.json` | 11–12.12 | **done** (DEC-077; figures 22–23, two AIA ΔMAE columns, 23 figures indexed) |
| W-06 | Optional, lowest priority: rate-of-change OMNI features, pre-registered, validation-only | 12.12 | **done** (DEC-078/079; split result by form, not adopted) |
| W-07 | Report cascade: `RESEARCH_REPORT` (multimodal + negative findings + limitations), claim ledger, decision log | 13.12 | **done** (section 4b register with 11 entries, paper conclusion, limitations 13–14, claims 131/131) |
| W-08 | Full gate: `run_all --from 12`, `check_all`, completion attestations, reproducibility check | 14.12 | **done with documented qualification** (per-stage repro verified: 12, 13, 14, 47, 48, 20→21→27→30 identical at `--tolerance 1e-12`; single cold `--from 12` not run — 17–20 h and stages 35–43 unrunnable, committed-only) |
| W-09 | Handover: final commit + push, status summary, known-limitations register | **15.12** | **done** (`docs/HANDOVER.md`; final commit closes the 09.12 session) |

Rules: each stage gets its contract tests before it runs; a stage is finished only when
its artefacts exist and the gate is green; failures are reported, not worked around.

---

## 7. Acceptance criteria

1. `pytest tests` green, `ruff` and `mypy` clean.
2. `completion.json` verdict PASS with 22/22 checks and no undocumented gap.
3. Every number quoted in `RESEARCH_REPORT.md` traceable to a file in `results/` and
   present in `CLAIM_LEDGER.md`.
4. The 20-cell comparison table complete, with each cell labelled by evidence class.
5. Negative findings stated where they exist: 17/20 R² unreachable, coronagraph not
   estimable, AIA stages 35–43 not freshly reproducible, CME parameter regression negative.
6. Frozen split, thresholds and committed metrics unchanged.
7. Repository reproduces from `run_all_v2.py` on this machine.

---

## 8. Negative findings register (must appear in the final report)

| ID | Finding | Evidence |
|---|---|---|
| X-001 | In-transit CME features do not improve the 6–24 h solar wind forecast | `results/exp_11_cme_aware/` |
| X-004 | Arrival prediction is weak: 56 % within ±12 h, no better than climatology | `results/exp_10_cme_arrival/` |
| N-17 | 17 of 20 regression cells cannot reach R² 0.90 with these inputs | `results/exp_20_ceiling/` |
| N-18 | Coronagraph arm after acquisition completion (stage 53, DEC-090): primary test coverage 77/89; frozen LightGBM paired delta +0.23 h (CI includes 0), ridge −6.95 h (significantly worse) — estimable, null/harmful, nothing adopted (supersedes the earlier 0/89 not-estimable entry) | `results/exp_40_coronagraph_coverage/summary.json` |
| N-19 | AIA image input rejected for Vsw and Bz, kept for Bmag and Np | `results/exp_21_aia_image/` |
| N-20 | AIA stages 35–43 cannot be re-run: source corpus deleted | DEC-071 log, retention policy 07.12 |
| N-21 | CME speed/width/PA regression is worse than climatology | `results/exp_05_cme_parameters/` |
| N-22 | Earth-directed forecast arm is near chance without eruption-time quantities | `results/exp_31_earth_directed/` |
| N-23 | The daily AIA 193/211 image block does not improve the frozen ridge or LightGBM cells: 40 of 40 paired deltas are negative and every interval excludes zero | `results/exp_34_multimodal_thin/summary.json` |
| N-24 | CME arrival speed is not skilful: no arm beats the train-period median (83.82 km/s MAE), and the propagation geometry `v_linear + a·tau` is invalid when the catalogue acceleration is extrapolated over 1 AU | `results/exp_35_optional_outputs/speed.json` |
| N-25 | CME-associated disturbance (`dst_min ≤ −50 nT`) is not skilful: ROC-AUC at or below chance, Brier worse than the training base rate | `results/exp_35_optional_outputs/disturbance.json` |
| N-26 | Rate-of-change features are not adopted: ridge significantly hurt in 16/20 cells (differences lie in the span of existing columns); LightGBM gains in 14/20 stay under ~2 % of MAE | `results/exp_36_rate_of_change/summary.json` |
| N-27 | Tripling boosting rounds hurts in 40/40 comparisons (median −1.98 % LightGBM, −2.92 % XGBoost): capacity is not the binding constraint; no round/tree count reaches fixed accuracy targets from these inputs | `results/exp_37_capacity_probe/summary.json` |
| N-28 | Validation-only attempt (tuned boosters, ensemble, 72/168/648 h recurrence lags) flags 1/17 unreachable cells promising (still negative validation R²); no +12 h cell near R² 0.70 | `results/exp_38_unreachable_attempt/summary.json` |
| N-30 | STEREO-A arm at the event-time join is NOT ESTIMABLE: 17/89 primary test events covered (window targets sit after eruption); LightGBM null, ridge harmful on the covered subset. Features for all 2,123 verified frames extracted and stored | `results/exp_41_stereo_arm/summary.json` |
| N-31 | Windowed STEREO arm (features as-of eruption+24 h, 83/89 evaluable) is null for LightGBM (paired −0.98 h, CI includes 0) and harmful for ridge — item 4 closed under both causal join designs | `results/exp_42_stereo_windowed/summary.json` |
| N-32 | C3 coronagraph arm (76/89 both-covered) is null: LightGBM paired vs LASCO arm +0.74 h, CI includes zero | `results/exp_43_c3_arm/summary.json` |
| N-33 | STEREO +48 h window and A+B arms null for LightGBM, harmful for ridge — STEREO design grid exhausted at ~0 effect | `results/exp_44_stereo_w48/summary.json` |
| N-34 | Drag-based propagation (train-fitted γ=2.0e-8/km) beats constant-speed physics (+7.72 h paired) but loses significantly to train median and LightGBM | `results/exp_45_drag_model/summary.json` |
| N-35 | C3-only arm null: LightGBM paired vs base −0.51 h (CI includes 0) on 76 covered test events; ridge worse | `results/exp_47_c3_only/summary.json` |
| N-36 | STEREO +48h window null (LightGBM −0.45 h, CI includes 0); B-headline NOT ESTIMABLE on test (0 covered, B ended 2014) — train-era diagnostic in-sample only | `results/exp_48_stereo_w72/summary.json` |
| N-37 | Ambient-profile drag (Carrington-recurrence profile) improves constant-w drag by +2.50 h paired (CI excludes 0) but still loses significantly to train median and LightGBM | `results/exp_49_drag_profile/summary.json` |
| N-38 | STEREO +72h window null (LightGBM −1.51 h, CI includes 0, 38 evaluable); B-headline NOT ESTIMABLE on test (0 covered, B ended 2014) — train diagnostic in-sample only. STEREO grid exhausted | `results/exp_50_stereo_w72/summary.json` |

---

## 9. Daily check-in log

Each entry: **green** (done and verified) / **red** (failed or blocked) / **pending** /
**next action**.

### 2026-12-08

- **Green** — three red tests fixed (strict-JSON artefact, superseded downloader contract,
  execution-order contract); 233 tests pass; mypy clean; cascade `22 → 21 → 27 → 30`
  green; completion 22/22; claims 126/126; pushed as `4158778`.
- **Green** — stage 46 coronagraph features (3,751 × 57) and the coverage-limited arrival
  arm committed; reported as NOT ESTIMABLE with counts, not as a delta.
- **Green** — master prompt adopted; superseded audit archived; this spec written.
- **Next action** — W-03: pre-register DEC-073 and build stage 47 (thin multimodal).

### 2026-12-09

- **Green** — stage 47 thin multimodal (DEC-073 pre-registration, DEC-074 result): OMNI 64
  features vs OMNI + 257 AIA 193/211 columns (8×8 block means, frame differences, frame
  age), causal join with 24 h maximum age, 98.2 % test frame coverage at a median age of
  12 h, both arms scored on identical rows. Across 20 cells × 2 forms **40 of 40 paired
  ΔMAE are negative and every 95 % bootstrap interval excludes zero**, worst at Vsw +24 h
  (LightGBM −8.00 km/s); the image block is neutral to harmful at tree level, matching
  DEC-048/049. No committed model or metric replaced.
- **Green** — report section 2.16, figure 21, two claim rows and the reachability
  paragraph (`3 of 20` at R² 0.90) wired into the research report; 3/20 reachable and
  17/20 unreachable now stated in the report itself.
- **Green** — stage 48 optional outputs (DEC-075 pre-registration, DEC-076 result): arrival
  speed `v_icme` on 79/9/89 documented associations — train-median MAE 83.82 km/s, best
  learned form LightGBM 80.82 km/s with paired ΔMAE −3.00 (CI [−4.73, +10.36]), and the
  pre-registered geometry `v_linear + a·tau` at 1197.57 km/s (bias +843.19) because the CDAW
  acceleration cannot be extrapolated over 1 AU; a constant-speed diagnostic still loses to
  the median by 157 km/s. Disturbance `dst_min ≤ −50 nT` on 79/9/88 events (47/5/46
  positives): logistic PR-AUC 0.555 vs base 0.523 but ROC-AUC 0.493 and Brier 0.363 against
  0.255 for the base rate; LightGBM ROC-AUC 0.451. **Both are estimable and neither is
  skilful** — recorded as N-24/N-25, no committed model or metric replaced. The prior
  assumption that no disturbance labels existed was wrong (`dst_min` is measured for 614 of
  623 association records) and is corrected in the report.
- **Green** — stage 48 registered in `run_all_v2.py` (after 47, before 20), execution-order
  contract updated (probe `49`), report section 2.17, two limitations rows (13–14), three
  claim rows (C-228..C-230); claims 131/131 matched, 0 drifted.
- **Green** — W-05 evaluation refresh under DEC-077 (presentation only, no refit): figures 22
  and 23 add observed-vs-forecast parity and residual distributions for all four parameters
  (Vsw, Np, |B|, Bz) at +1/+24 h and +1/+6/+24 h; `table_selected` now carries `AIA ΔMAE
  ridge` and `AIA ΔMAE LightGBM` for every one of the 20 cells, copied from the stage-47
  artefact. `figure_index.json` lists 23 figures with relative paths; 4 contract tests added.
- **Green** — W-07 report cascade: `RESEARCH_REPORT.md` section 4b is a negative-findings
  register generated from the artefacts (11 entries: X-001, X-004, N-17..N-25; every row
  quotes the file that produced its number), the paper conclusion points at it, limitations
  13–14 cover the two optional outputs, and three contract tests keep the register aligned
  with `TODO.md` §8 and well-formed (escaped pipes). Claims 131/131 matched, 0 drifted;
  decision log 77 rows.
- **Green** — stage 14 trees re-run complete (85 min, exit 0) and reproduced:
  `compare_results.py --tolerance 1e-12` on `results/exp_03_trees` reports 123
  tracked artefacts identical (only wall-clock keys ignored). Per-stage
  reproducibility now covers stages 12, 13, 14, 47, 48 and the 20→21→27→30
  cascade; a single cold `run_all --from 12` was not run (17–20 h; stages
  35–43 unrunnable and committed-only).
- **Green** — `docs/HANDOVER.md` written (deliverables, findings with claim
  references, reproduce instructions, evidence classes, limitations, governance);
  W-08 closed with the qualification above and W-09 done.
- **Green** — W-06 stage 49 rate-of-change experiment (DEC-078 pre-registration, DEC-079
  result): 20 first-difference features on identical rows, stage-47 protocol. The split
  matches the registered span argument — ridge significantly hurt in 16/20 cells (median
  −0.42 % of MAE), LightGBM significantly helped in 14/20 with 0 hurt (median +0.88 %,
  max +2.09 %), validation concordant (18/20 vs 6/20). Nothing adopted; committed cells
  unchanged. Report section 2.18, register entry N-26, one claim row.
- **Green** — stage 50 capacity probe at the supervisor's request (DEC-080 pre-registration,
  DEC-081 result): tripled boosting rounds (LightGBM 600→1800, XGBoost 500→1500) are
  significantly worse in **40 of 40** comparisons (median −1.98 % / −2.92 % of MAE;
  validation agrees unanimously). Capacity is empirically not the binding constraint,
  confirming stage 33; the requested fixed accuracy targets remain unreachable from these
  inputs. Nothing adopted. Report section 2.19, register entry N-27, one claim row.
- **Green** — stage 51 unreachable-cells attempt at the supervisor's request (DEC-082
  pre-registration, DEC-083 result): tuned boosters, histogram boosting, ensemble and
  72/168/648 h recurrence lags compared on validation only (test never read). **1 of 17**
  cells flags promising (|B| +24 h, +2.68 % MAE, validation R² still −0.096); all other
  best gains ≤ +1.26 %. Nothing adopted; the 17 cells remain unreachable. Report section
  2.20, register entry N-28, one claim row.
- **Green** — stage 52 reproducibility re-run identical (checkpoint `b0cbcbe`), then DEC-088
  LASCO completion: C2 series resolved to 2026-01-10 (5,626 verified, all SHA-256 checked),
  stage-46 features regenerated, coverage recomputed (primary test **77/89**).
- **Green** — stage 53 frozen coronagraph-arm evaluation (DEC-089/090): LightGBM paired
  Δ +0.23 h (CI includes 0), ridge −6.95 h (significantly worse). N-18 superseded; nothing
  adopted or refitted. Report section 2.22, claim C-235.
- **Green** — STEREO acquisition verified (2,123 frames SHA-checked, 170/177 events ≥1
  frame; `reports/finalization/STEREO_VERIFICATION_REPORT.md`) and stage-54 arm evaluated
  (DEC-093/094): features extracted for all frames, but the event-time STEREO-A join covers
  only 17/89 test events → **NOT ESTIMABLE** by the pre-registered rule (LightGBM null,
  ridge harmful on that subset). Report section 2.23, register N-30, claim C-236.
- **Green** — stage 55 windowed STEREO arm completing item 4 (DEC-095/096): features
  as-of eruption+24 h cover **83/89** test events (estimable); LightGBM paired Δ −0.98 h
  (CI includes 0), ridge significantly worse. Both causal join designs now measured;
  nothing adopted. Report section 2.24, register N-31, claim C-237.
- **Green** — stages 56–59 complete (DEC-097…102): C3 arm null (LightGBM +0.74 h n.s.),
  STEREO +48h/B arms null, drag baseline beats naive physics but not median/LightGBM,
  mm-arm checkpoint inference bit-exact (LSTM) / 2e-05 (Transformer), CNN-LSTM IG +
  Grad-CAM profile computed. Sections 2.25–2.27, registers N-32…N-34, claims C-238…240.
- **Green** — stages 60–61 complete the last variants (DEC-104…106): C3-only arm null
  (LightGBM −0.51 h n.s., 76 covered); STEREO +48h null (−0.45 h n.s., 80 evaluable);
  B-headline NOT ESTIMABLE on test (0 covered, pre-registered; train diagnostic
  in-sample only). Sections 2.28–2.29, registers N-35/N-36, claims C-241/C-242.
- **Green** — stage 62 ambient-profile drag (DEC-107/108): profile improves constant-w
  drag by +2.50 h paired (CI excludes 0) but still loses to median (−5.04 h) and
  LightGBM (−5.31 h). Section 2.30, register N-37, claim C-243.
- **Green** — supervisor sign-off recorded (DEC-109): handover approved as-is with the
  documented limitations; paper header now reads supervisor-approved for circulation.
  AIA-6h acquisition remains separately gated (not started).
- **Green** — stage 63 completes the STEREO grid (DEC-105/112): +72h window ESTIMABLE
  (38 evaluable) and null (LightGBM −1.51 h n.s.); B-headline NOT ESTIMABLE on test
  (0 covered, pre-registered). Section 2.31, register N-38, claim C-244.
- **Next action** — none required: buffer to the 15.12 handover (all work items closed).
