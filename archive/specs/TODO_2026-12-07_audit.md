# TODO — ISW-CME completion plan (deadline 2026-12-20)

_Generated 2026-12-07 by auditing the repository against the project prompt, section by
section. Every "complete" row cites an artefact on disk; every gap is a row in section 2
and becomes a step in section 4. Evidence labels: `[VERIFIED-RESULT]`, `[VERIFIED-DATA]`,
`[VERIFIED-CODE]`, `[NOT-AVAILABLE]`, `[INFERRED]`. Steps are executed one at a time in
section 4 order; the status column is updated as each step finishes._

## 1. Completed progress (audit vs the prompt)

| Prompt ref | Requirement | Status | Evidence |
|---|---|---|---|
| §1.1 | NASA OMNIWeb inputs | COMPLETE | `[VERIFIED-DATA]` `omniweb/` (100 MB) + `data/raw/.../Omniweb/` (raw .lst + clean parquet) |
| §1.2/§1.3 | SDO/AIA 193 Å and 211 Å | COMPLETE | `[VERIFIED-DATA]` `SWP_193` 5,662 + `SWP_211` 5,638 FITS; DEC-064 |
| §1.4 | NASA DONKI + SOHO/LASCO CDAW catalogues | COMPLETE | `[VERIFIED-RESULT]` 9,003 DONKI records (DEC-039), CDAW cross-check 8,129 pairs, Jaccard 0.324 (DEC-041) |
| §2 OMNI | read/validate, UTC, missing/invalid, duplicates, normalization, sequences | COMPLETE | `[VERIFIED-RESULT]` stage 12 quality report `results/exp_01_dataset/data_quality_omni.json` (140,496 rows, 0 duplicate timestamps); `load_omni()` enforces UTC + dedup; per-fit scalers; lookback-24 sequences |
| §2 OMNI | time-continuity check | COMPLETE (gap statistics reported, no rows imputed) | `[VERIFIED-RESULT]` same quality report (`nan` counts per column) |
| §2 AIA | read FITS, verify wavelength/time, resize/normalize, align 193/211, chronological sequences | COMPLETE | `[VERIFIED-CODE]` `vssc_sw/data/aia.py` `_discover()` per-wavelength trees; row-to-frame pairing measured in stage 40 (DEC-058/059); 64 px grid cache |
| §2 AIA | calibration / degradation correction | PARTIAL — not applied (aiapy not installed, G-02) | `[NOT-AVAILABLE]` `requirements.txt` optional block |
| §2 CME | read catalogues, standardize, match observations, generate targets | COMPLETE | `[VERIFIED-RESULT]` `data/raw/cme/cme_catalog.parquet`, `matched_events.parquet`; occurrence targets 6/12/24 h |
| §2 CME | identify Earth-directed events with reliable labels | PARTIAL — CDAW `is_halo` is the proxy; sources disagree (κ 0.06) | `[VERIFIED-RESULT]` RESEARCH_REPORT §4 limitation 3; `halo_table()` stage 31 |
| §3 | timestamp alignment, causality ("all input existed at prediction time") | COMPLETE | `[VERIFIED-RESULT]` 12 leakage checks pass in stage 12; embargo purge; 6 h CME reporting lag (stage 23) |
| §3 OMNI features | lags, rolling mean/std, cyclic time | COMPLETE | `[VERIFIED-DATA]` `dataset_manifest_core.json` feature_cols (64) |
| §3 OMNI features | rate of change | NOT BUILT (no such column in the 64) | `[NOT-AVAILABLE]` manifest feature list |
| §3 AIA features | image features, temporal image changes, CNN embeddings | COMPLETE | `[VERIFIED-RESULT]` 4×4 grid means (`aia.grid: 4`), relative features (stage 18), fusion CNN (stage 43) |
| §3 AIA features | active-region / coronal-hole information | NOT BUILT (no AR/CH catalogue acquired) | `[NOT-AVAILABLE]` |
| §3 CME features | speed, width, position angle, source location, propagation | COMPLETE | `[VERIFIED-RESULT]` `results/exp_05_cme_parameters/`, stage 22 input table |
| §4 | persistence, RF, XGBoost, LightGBM | COMPLETE | `[VERIFIED-RESULT]` `results/exp_02_baselines/`, `exp_03_trees/` |
| §4 | LSTM, GRU, TCN, Transformer | COMPLETE | `[VERIFIED-RESULT]` `results/exp_19_deep/` (DEC-040) |
| §4 | CNN-LSTM | NOT BUILT | `[NOT-AVAILABLE]` no `cnn_lstm` in `src/` or `scripts/` |
| §4 | separate model per horizon; Vsw 1/3/6/12/24 h + Np + Bz | COMPLETE | `[VERIFIED-RESULT]` RESEARCH_REPORT §2 (20 tasks, 4 parameters) |
| §5 Task A | CME occurrence 6/12/24 h | COMPLETE | `[VERIFIED-RESULT]` `results/exp_04_cme_occurrence/` (PR-AUC/ROC-AUC/Brier + precision/recall/F1) |
| §5 Task B | CME speed, width, PA | COMPLETE (negative: R² < 0 vs climatology) | `[VERIFIED-RESULT]` `results/exp_05_cme_parameters/` |
| §5 Task B | CME classification output | COMPLETE (halo classifier delivered as Task C, stage 44; width/PA targets in stage 16) | `[VERIFIED-RESULT]` `results/exp_31_earth_directed/`, `results/exp_05_cme_parameters/` |
| §5 Task C | Earth-directed probability / classification | COMPLETE (DEC-068) — forecast arm 75 pre-eruption features, nowcast arm adds eruption-time catalogue quantities | `[VERIFIED-RESULT]` `results/exp_31_earth_directed/earth_directed.json`: 24,489 events, test PR-AUC 0.1087 (forecast) / 0.5040 (nowcast) vs base 0.0913, ROC-AUC 0.8450 |
| §5 Task D | arrival time: physical vs ML comparison | COMPLETE | `[VERIFIED-RESULT]` `results/exp_10_cme_arrival/` physics 29.0 h vs learned 13.5 h vs median 13.7 h (89 events) |
| §5 Task D | travel time, arrival speed | travel time COMPLETE; arrival speed NOT BUILT | `[VERIFIED-RESULT]`/`[NOT-AVAILABLE]` |
| §6 | chronological split, train-only normalization, leakage prevention | COMPLETE | `[VERIFIED-RESULT]` split years 2016/2019/2026, embargo, per-fit scalers, stage-12 checks |
| §6 | early stopping, saved models/preprocessing/config/logs | COMPLETE | `[VERIFIED-RESULT]` `models/` (25.3 GiB, sha256 manifest), `results/logs/stage*.log` |
| §6 | hyperparameter tuning | NOT DONE — model families/hyper-parameters fixed a priori (DEC-006) | `[VERIFIED-CODE]` `config/paths.yaml` models block |
| §7 | multimodal OMNI+AIA fusion, CNN images + temporal model, compare vs individual | COMPLETE (as stages 18/21/43) | `[VERIFIED-RESULT]` `results/exp_24_stage43/` — probe not successful, 1/4 keeps |
| §7 | CME catalogue + coronagraph inputs, attention, 5 separate output heads | NOT BUILT | `[NOT-AVAILABLE]` |
| §8 | SW: MAE, RMSE, R², persistence skill | COMPLETE | `[VERIFIED-RESULT]` RESEARCH_REPORT §2 + scorecard |
| §8 | classification: precision, recall, F1, PR-AUC, ROC-AUC | COMPLETE (occurrence) | `[VERIFIED-RESULT]` RESEARCH_REPORT §2.2 |
| §8 | classification: accuracy, confusion matrix | COMPLETE (reported beside PR-AUC, never instead of it) | `[VERIFIED-RESULT]` `results/exp_31_earth_directed/supplement_metrics.json` + RESEARCH_REPORT §2.14 (12 label/window/model cells at the frozen validation thresholds) |
| §8 | CME regression: MAE, RMSE, R² | COMPLETE | `[VERIFIED-RESULT]` RESEARCH_REPORT §2.3 |
| §8 | CME regression: median absolute error | COMPLETE (all four targets × three models) | `[VERIFIED-RESULT]` `results/exp_31_earth_directed/supplement_metrics.json`, RESEARCH_REPORT §2.14 (e.g. y_speed MedAE 116.0 km/s for the climatological median vs 127.7 for LightGBM) |
| §8 | arrival-time error in hours | COMPLETE | `[VERIFIED-RESULT]` 13.74 h MAE, 56 % within ±12 h |
| §8 | uncertainty, actual-vs-predicted, error analysis | COMPLETE | `[VERIFIED-RESULT]` stage 17 conformal coverage tables; figures; extreme-event/regime analysis |
| §9 | full input-to-output workflow | COMPLETE as a chain, with the gaps below bolted on | `[VERIFIED-CODE]` `scripts/run_all_v2.py` |
| §10 | outputs 1,2,3,4,6,8,9,10,12,13,14,15 | COMPLETE | `[VERIFIED-RESULT]` reports/, results/figures, figure_index.json, model_manifest |
| §10.5 | Earth-directed classification output | COMPLETE (DEC-068) | `[VERIFIED-RESULT]` `results/exp_31_earth_directed/` + RESEARCH_REPORT §2.13 |
| §10.7 | expected CME-associated solar-wind disturbance output | MISSING | `[NOT-AVAILABLE]` no disturbance artefact |
| §10.11 | feature importance + explainability | COMPLETE | `[VERIFIED-CODE]` `src/vssc_sw/evaluation/importance.py` (SHAP `TreeExplainer`) + stage-28 family ablation |
| §11 | staged development, tests, RTX 3050, no fabrication, honest limitations | COMPLETE | `[VERIFIED-RESULT]` `check_all` green (203 tests as of steps S-04/S-06); limitations list in RESEARCH_REPORT §4 |

## 2. Non-completed progress (the work to finish)

| ID | Gap | Prompt ref | Approach |
|---|---|---|---|
| N-01 | **Coronagraph images** — LASCO C2/C3 + STEREO COR1/COR2 never acquired | §1.5, §2, §3, §5D input, §7 | bounded daily-cadence FITS acquisition from official archives with a manifest (same discipline as DEC-037/064), then preprocessing + features |
| N-02 | **Task C — Earth-directed CME classification** — **CLOSED by steps S-02/S-03 (07.12.2026)** | §5C, §10.5 | stage 44 on the existing CDAW catalogue (label `is_halo`; DONKI chunks carry no `isEarthDirected` field — verified 2026-12-07), artefact `results/exp_31_earth_directed/` |
| N-03 | **CNN-LSTM** in the model comparison — **CLOSED by step S-04 (07.12.2026)** | §4 | stage 45, pre-registered DEC-069: +25 fits, honest negative (won 0/20 base and 0/5 multimodal selections, `deep_beats_tree` unchanged at 3/20), artefact `results/exp_32_cnn_lstm/cnn_lstm.json` |
| N-04 | **Integrated multimodal model** — CME + coronagraph inputs, attention, separate heads (SW / occurrence / parameters / arrival / disturbance) | §7 | new stage after N-01 and N-02 exist |
| N-05 | **Classification accuracy + confusion matrix; CME median absolute error** — **CLOSED by step S-03 (07.12.2026)** | §8 | `results/exp_31_earth_directed/supplement_metrics.json` renders all three from predictions already on disk (stage 15 thresholds, stage 16 test predictions); reported beside, never instead of, PR-AUC |
| N-06 | **Arrival-speed estimate** ("when supported") | §5D | add to stage-22 outputs where the propagation model yields it |
| N-07 | **CME-associated solar-wind disturbance expectation** | §7 head, §10.7 | derived output joining stage-22 arrival predictions with the L1 forecast |
| N-08 | Rate-of-change features; active-region/coronal-hole features | §3 | rate-of-change is cheap (new experiment → pre-register); AR/CH needs a new catalogue — document as limitation if not acquired |
| N-09 | Hyperparameter tuning | §6 | optional; only if time remains after N-01…N-07 (pre-registered, validation-only) |
| N-10 | AIA degradation correction (aiapy) | §2 | optional; installing it changes AIA inputs → would invalidate committed AIA results; keep as documented limitation (G-02) unless re-running the AIA line |

## 3. Input-to-output implementation plan (prompt §9)

| Chain step | State today | Step that completes it |
|---|---|---|
| Raw datasets | OMNI, AIA 193/211, DONKI, CDAW on disk; **coronagraph Tier 1 partially acquired** (3,073 verified frames at the 2026-12-08 stop; resumable) | S-06 (resume)…S-07 (N-01) |
| Data validation | stage 12 quality report + download manifests | S-06 (coronagraph manifest/validation joins it) |
| Data preprocessing | OMNI/AIA/CME done | S-07 (coronagraph FITS → features) |
| Timestamp alignment | merge_asof + causality checks done | S-07 (coronagraph join) |
| Feature engineering | OMNI/AIA/CME done; rate-of-change and coronagraph missing | S-07 (coronagraph features), S-15 (rate-of-change, optional) |
| Training sample generation | done for all current tasks (incl. Task C, stage 44) | S-09 (multimodal samples) |
| Train/val/test splitting | done, frozen | reuse everywhere (no new split) |
| Model training | trees/deep/fusion/**CNN-LSTM** done (stage 45); multimodal-integrated missing | S-09 (multimodal); Task C closed at stage 44 |
| Model validation | validation-MAE/PR-AUC-only selection (DEC-006, DEC-068) done | reuse |
| Model testing | test read once per experiment done | reuse |
| Model comparison | done for current model set (incl. CNN-LSTM, 5 archs) | S-11 (coronagraph/multimodal rows join the tables) |
| Best model selection | done | S-11, S-12 |
| Multimodal fusion | OMNI+AIA only | S-09 (N-04) |
| Final predictions | SW + occurrence + parameters + arrival + Earth-directed done | S-09, S-10 (disturbance) |
| Evaluation | metrics done except arrival speed and disturbance | S-10 (N-06/N-07); accuracy/confusion/MedAE closed at stage 44 |
| Scientific visualizations | figure_index.json pipeline done | S-11 (new figures join the index) |
| Research documentation | reports current at DEC-068 | S-12, S-13 (cascade + completion) |

## 4. Steps (one by one — deadline 2026-12-20)

| # | Step | Closes | Due | Status |
|---|---|---|---|---|
| S-01 | Write this audit + plan; commit | — | 07.12 | done (this file) |
| S-02 | Pre-register **DEC-068** (stage 44: Task C + classification metrics) and implement `scripts/44_earth_directed.py` + tests | N-02, N-05 | 07.12 | **done** 07.12 — DEC-068, `src/vssc_sw/v2/earth_directed.py`, `tests/test_v2_stage44.py` (8 tests) |
| S-03 | Run stage 44; verify metrics; report cascade `21→27→30` if claims change | N-02, N-05 | 08.12 | **done** 07.12 — stage 44 OK (24,489 events), claims 123/123, `check_all` green (181 tests) |
| S-04 | Pre-register **DEC-069** (stage 45: CNN-LSTM in the deep comparison) + implement + run | N-03 | 08.12 | **done** 07.12 — DEC-069, stage 45 OK (177 fits, +25 CNN-LSTM), honest negative: 0/20 selections changed, `check_all` green (203 tests) |
| S-05 | Coronagraph source prototype: probe SOHO/LASCO and STEREO archive URLs, measure file size/rate, fix the bounded scope (cadence, window, instruments) | N-01 | 09.12 | **done** 07.12 — only Helioviewer API reachable (SOHO 404, STEREO SSC dead, ESA 503, NRL 400); C2 320 KB / C3 490 KB, ~13 img/min; scope fed into DEC-070 |
| S-06 | Pre-register **DEC-070** (coronagraph acquisition scope) + acquire with manifest + verify (throttled, resumable) | N-01 | 10–12.12 | in progress — DEC-070 appended, downloader + 14 contract tests green; **Tier-1 acquisition started 08.12 and stopped on request at 3,073 verified frames** (manifest atomic, resumable; see log 08.12) |
| S-07 | `scripts/46_coronagraph_features.py`: FITS read/validate, preprocessing, chronological sequences, feature table | N-01, §2/§3 | 13.12 | pending |
| S-08 | Re-run stage 22 with coronagraph features added (arrival model comparison) | §5D input | 14.12 | pending |
| S-09 | Pre-register **DEC-072** + stage 47: **integrated multimodal model** (OMNI + AIA + CME catalogue + coronagraph; attention; five heads) vs individual models | N-04 | 15–16.12 | pending |
| S-10 | Stage 48: **disturbance expectation** output + arrival speed where supported | N-06, N-07 | 17.12 | pending |
| S-11 | Evaluation refresh: accuracy/confusion matrix, MedAE, new comparison tables, actual-vs-predicted figures into `figure_index.json` | N-05, §10 | 18.12 | pending |
| S-12 | Report cascade `21 → 27 → 30 → synthesis`, claim ledger, decision log check | §10.13/15 | 19.12 | pending |
| S-13 | Final `check_all`, completion-report refresh, commits — **project finished** | §10 | **20.12.26** | pending |
| S-14 | Buffer / re-run anything green-failed | — | 20.12.26 | pending |

Optional if time remains (lowest priority): S-15 rate-of-change features (N-08), S-16
validation-only hyperparameter tuning (N-09). Explicitly out of scope: N-10 (aiapy) — it
would invalidate committed AIA results and is documented as limitation G-02 instead.

## 5. Execution log

_Updated as steps complete; each entry records what ran, what it produced, and the gate
state after it._

**2026-12-07 — S-01.** Repository audited against the prompt section by section; this
file written (sections 1–4) and committed (`e49e71f`). Evidence labels applied to every
completed row; every gap became a section-2 row and a section-4 step.

**2026-12-07 — S-02.** DEC-068 appended to `docs/DECISION_LOG.md` (68 rows, 7 cells each,
sequential ids; log validator green). It pre-registers stage 44: one sample per CDAW CME
from 2010 (24,489 events after the same row filter as the parameter table), label
`is_halo`, two arms (forecast = pre-event L1 6 h window + previous-day AIA + month
sin/cos; nowcast = adds `linear_speed_kms`, `speed2_final_kms`, `speed2_20rs_kms`,
`accel_mss`, `mass_g`, excluding `width_deg`/`central_pa_deg`/`mpa_deg` for circularity),
candidates logistic + LightGBM, split 2010-16/2017-19/2020-26, selection by validation
PR-AUC, threshold by validation max-F1 then frozen, test read once. Implemented as
`src/vssc_sw/v2/earth_directed.py` + `scripts/44_earth_directed.py` +
`tests/test_v2_stage44.py` (8 tests, `[VERIFIED-CODE]`), registered in
`scripts/run_all_v2.py` before stage 20. AIA features were re-extracted first
(`scripts/04_extract_aia.py` → 11,300 rows, 0 failures, `[VERIFIED-DATA]`) because stage
16/44 both read `data/processed/aia_features.parquet`.

**2026-12-07 — S-03.** Stage 44 run: `STAGE 44 OK`, `results/exp_31_earth_directed/`
(`earth_directed.json`, `supplement_metrics.json`, two markdown tables, plus
`data/processed/v2/earth_directed_table.parquet`). `[VERIFIED-RESULT]` forecast arm
selected LightGBM, test PR-AUC 0.1087 (95 % CI [0.0978, 0.1215]) against base 0.0913,
ROC-AUC 0.5742; nowcast arm selected LightGBM, test PR-AUC 0.5040 (95 % CI
[0.4639, 0.5424]), ROC-AUC 0.8450, accuracy 0.9087, F1 0.5306 at the validation-frozen
threshold 0.2652 (TP 503 / FP 503 / FN 387 / TN 8,354). The section-8 supplement renders
stage-15 accuracy + confusion (12 label/window/model cells) and stage-16 MedAE (12
target/model pairs) from predictions already on disk — no re-fit, no re-selection.
Report cascade run: `21_reports_v2.py` (new RESEARCH_REPORT §2.13/§2.14, T1-O row,
limitation 12, 4 new claim rows) → `27_verify_claims.py` 123/123 matched, 0 drifted →
`30_completion_report_v2.py` (26 attestations, 22 checks passed, 5 documented gaps) →
`make_synthesis_report.py` (claims 135, decisions 68). Gate: `check_all` lint PASS,
types PASS, **181 passed**. Committed with stage 44 and the TODO update.

**2026-12-07 — S-04.** DEC-069 appended (69 rows) pre-registering CNN-LSTM as the
fifth deep family: causal 1-D conv (kernel 3, 64 channels, ReLU, left-pad only) ahead
of the unchanged 2-layer LSTM; `cnn_kernel: 3` / `cnn_channels: 64` frozen before the
first fit; stage 45 delegates to `32_deep_models_v2.main()` so the 152 cached fits are
re-read and only new candidates train. Implemented `CNNLSTMNet` in
`src/vssc_sw/v2/deep.py` (`ARCHS` now 5 families), stage-45 wrapper
`scripts/45_cnn_lstm.py`, registration in `run_all_v2.py` before stage 20, report
wiring (§2.15 `cnn_section`, `arch_names()`, `deep_stats()["architectures"]`), tests
(`tests/test_v2_stage45.py`, 16 tests). Run: `STAGE 45 OK`, fits 152 → 177 (+25,
152 reused), artefact `results/exp_32_cnn_lstm/cnn_lstm.json`. `[VERIFIED-RESULT]`
honest negative — CNN-LSTM selected in **0/20** base and **0/5** multimodal tasks,
selections changed **0**, mostly rank 4 of 5 by validation MAE; the 4-arch
counterfactual (validation records only) equals the 5-arch selection everywhere;
`deep_beats_tree` unchanged at **3/20**, `multimodal_better` 0/5. Manifest refreshed
(stage 26: 1,015 files, 164 models), cascade `21→27→30→synthesis` green (claims
**124/124** matched after the `arch_names()` claim row, decisions 70 after DEC-070,
stages 35), gate `check_all` lint PASS / types PASS / **203 passed, 0 skipped**.

**2026-12-07 — S-05.** Coronagraph source probe (no frames acquired, read-only):
SOHO LASCO FITS tree paths all 404, STEREO SSC image-search CGI answers "No files
found" (FTP deactivation), ESA ESAC 503, NRL sharpp CGI 400, VSO resolves to the
same dead paths — only the Helioviewer API v2 answers. `[VERIFIED-DATA]` measured:
`getDataSources` coverage (C2/C3 1997-02→2026-12-07, COR2-B ends 2014-09-27), frame
sizes C2 320 KB / C3 490 KB / COR2 265 KB / COR1 73 KB, six C3 downloads in 29.9 s at
0.5 s delay (~13 img/min), `getClosestImage` returns exact obs time + WCS, JP2 decodes
(cv2 5.0.0, Pillow JPEG2000), and the gap hazard (a 2015-07-15 COR2-A target answered
with the 2015-07-14 19:51 frame → a tolerance rule is mandatory). Scope proposal
carried into DEC-070.

**2026-12-07 — S-06 (in progress).** DEC-070 appended (70 rows) pre-registering the
acquisition: Helioviewer API v2, Tier 1 = LASCO C2/C3, Tier 2 = STEREO COR1/COR2
(B capped 2014-09-27), window 2010-01-01…2026-01-10 daily at 00:00 UTC, ±12 h
tolerance (else `gap` row), dedup by `image_id`, raw JP2 as received, manifest
`download_manifest_coronagraph.csv` (atomic rewrite every 10), ≤2 workers, ≥0.5 s
delay, backoff on 429/503, Tier 1 before Tier 2, JP2→FITS conversion deferred to
S-07 as a documented format deviation. Implemented `scripts/download_coronagraph.py`
+ `config/paths.yaml` `coronagraph_dir` + 14 contract tests
(`tests/test_v2_coronagraph_download.py`, offline/mocked, no network). `[VERIFIED-RESULT]`
dry-run: **11,708** Tier-1 samples planned, rate envelope enforced by the CLI.
Remaining for S-06: the acquisition run itself + manifest verification.

**2026-12-08 — S-06 execution, first full pipeline re-run, and two incidents fixed.**
Built `scripts/window_runner.ps1` + `run_window.bat` (one CMD window, two jobs,
live `[TRAIN]`/`[CORO]` tails, 30 s status banner with countdown, `taskkill /T /F`
hard stop at 23:30; `-Test` mode smoke-tests the mechanics, and `-SkipCoro` /
`-TrainArgs` now parameterise the job list). Tier-1 acquisition started 15:29 and
was stopped on instruction at 19:12 with **3,073 verified frames** in
`download_manifest_coronagraph.csv` (JP2 signature + cv2 decode + dimension check
on arrival); the manifest is atomic, so the pull resumes from the last flushed
sample. The pipeline re-ran stages 12→34 (all exit=0, about 4.7 h) and then
**failed at stage 35 in 5 s**: `scripts/35_aia_cadence.py:151` raised
`IndexError` on an empty frame array because the 6-hourly corpus
(`SWP_193_6h`/`SWP_211_6h`) and the five extra EUV channels had been deleted by
the committed 07.12 retention policy (47.9 GiB, marked re-downloadable). The
failed run also wrote a 594-byte empty cache, `data/processed/aia_images_6h_64.npz`,
now renamed `aia_images_6h_64.npz.failed-empty-20261208` and kept as evidence.
Consequence recorded rather than hidden: stages 35–43 cannot be rebuilt from raw
data without re-running `scripts/download_aia_6h.py`; their committed artefacts
stand and were not overwritten, and every stage that does not consume the 6 h
corpus (44, 45, 20, 21, 27, 30) was re-run on the new data with `--from 44`.
A second defect surfaced when stage 45 was re-run on a warm cache: its artefact
counted *fits trained by this invocation* (`fits_after − fits_before`), so a
re-run wrote `fits_cnn_lstm: 0`, the report sentence changed from "25 … trained"
to "0 … trained", and the K-11 contract test failed. **DEC-071** makes the
counts run-invariant (`fits_grid` 177, `fits_cnn_lstm` 25) and moves the
per-invocation work to `fits_trained_this_run` / `fits_reused_this_run`; the
producer, the report generator and the test moved in the same commit.
`[VERIFIED-RESULT]` after the fix: `21 → 27 → 30` all exit=0, completion
attestations **22/22 pass**, `pytest` **203 passed**, `check_all` green.
`compare_results.py --tolerance 1e-12` reports 5 files differing: the two
DEC-071/decision-count cells, `model_manifest.{json,csv}` `modified_utc`/`sha256`/
`bytes` churn from re-fitting untracked models, and one dict-serialised cell in
`seed_robustness.csv` at 4e-16 (below DEC-045's measured 2.8e-13). No scientific
number moved. Remaining for S-06: resume Tier 1 to the coverage target, then S-07.
