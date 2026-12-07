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
| §5 Task B | CME classification output | PARTIAL — width/halo classes reported, no dedicated classifier | `[INFERRED]` |
| §5 Task C | Earth-directed probability / classification | NOT BUILT as a task | `[NOT-AVAILABLE]` no `earth_directed` label anywhere in `src/` |
| §5 Task D | arrival time: physical vs ML comparison | COMPLETE | `[VERIFIED-RESULT]` `results/exp_10_cme_arrival/` physics 29.0 h vs learned 13.5 h vs median 13.7 h (89 events) |
| §5 Task D | travel time, arrival speed | travel time COMPLETE; arrival speed NOT BUILT | `[VERIFIED-RESULT]`/`[NOT-AVAILABLE]` |
| §6 | chronological split, train-only normalization, leakage prevention | COMPLETE | `[VERIFIED-RESULT]` split years 2016/2019/2026, embargo, per-fit scalers, stage-12 checks |
| §6 | early stopping, saved models/preprocessing/config/logs | COMPLETE | `[VERIFIED-RESULT]` `models/` (25.3 GiB, sha256 manifest), `results/logs/stage*.log` |
| §6 | hyperparameter tuning | NOT DONE — model families/hyper-parameters fixed a priori (DEC-006) | `[VERIFIED-CODE]` `config/paths.yaml` models block |
| §7 | multimodal OMNI+AIA fusion, CNN images + temporal model, compare vs individual | COMPLETE (as stages 18/21/43) | `[VERIFIED-RESULT]` `results/exp_24_stage43/` — probe not successful, 1/4 keeps |
| §7 | CME catalogue + coronagraph inputs, attention, 5 separate output heads | NOT BUILT | `[NOT-AVAILABLE]` |
| §8 | SW: MAE, RMSE, R², persistence skill | COMPLETE | `[VERIFIED-RESULT]` RESEARCH_REPORT §2 + scorecard |
| §8 | classification: precision, recall, F1, PR-AUC, ROC-AUC | COMPLETE (occurrence) | `[VERIFIED-RESULT]` RESEARCH_REPORT §2.2 |
| §8 | classification: accuracy, confusion matrix | NOT REPORTED | `[NOT-AVAILABLE]` (accuracy deliberately not headline — high base rate) |
| §8 | CME regression: MAE, RMSE, R² | COMPLETE | `[VERIFIED-RESULT]` RESEARCH_REPORT §2.3 |
| §8 | CME regression: median absolute error | NOT REPORTED | `[NOT-AVAILABLE]` |
| §8 | arrival-time error in hours | COMPLETE | `[VERIFIED-RESULT]` 13.74 h MAE, 56 % within ±12 h |
| §8 | uncertainty, actual-vs-predicted, error analysis | COMPLETE | `[VERIFIED-RESULT]` stage 17 conformal coverage tables; figures; extreme-event/regime analysis |
| §9 | full input-to-output workflow | COMPLETE as a chain, with the gaps below bolted on | `[VERIFIED-CODE]` `scripts/run_all_v2.py` |
| §10 | outputs 1,2,3,4,6,8,9,10,12,13,14,15 | COMPLETE | `[VERIFIED-RESULT]` reports/, results/figures, figure_index.json, model_manifest |
| §10.5 | Earth-directed classification output | MISSING (Task C) | `[NOT-AVAILABLE]` |
| §10.7 | expected CME-associated solar-wind disturbance output | MISSING | `[NOT-AVAILABLE]` no disturbance artefact |
| §10.11 | feature importance + explainability | COMPLETE | `[VERIFIED-CODE]` `src/vssc_sw/evaluation/importance.py` (SHAP `TreeExplainer`) + stage-28 family ablation |
| §11 | staged development, tests, RTX 3050, no fabrication, honest limitations | COMPLETE | `[VERIFIED-RESULT]` `check_all` 173 tests green; limitations list in RESEARCH_REPORT §4 |

## 2. Non-completed progress (the work to finish)

| ID | Gap | Prompt ref | Approach |
|---|---|---|---|
| N-01 | **Coronagraph images** — LASCO C2/C3 + STEREO COR1/COR2 never acquired | §1.5, §2, §3, §5D input, §7 | bounded daily-cadence FITS acquisition from official archives with a manifest (same discipline as DEC-037/064), then preprocessing + features |
| N-02 | **Task C — Earth-directed CME classification** | §5C, §10.5 | new stage on existing catalogues (CDAW halo + front-side position angle as the label; DONKI chunks as downloaded carry no `isEarthDirected` field — verified 2026-12-07) |
| N-03 | **CNN-LSTM** in the model comparison | §4 | new stage reusing the deep-stage harness, pre-registered |
| N-04 | **Integrated multimodal model** — CME + coronagraph inputs, attention, separate heads (SW / occurrence / parameters / arrival / disturbance) | §7 | new stage after N-01 and N-02 exist |
| N-05 | **Classification accuracy + confusion matrix; CME median absolute error** | §8 | add to the evaluation layer (reported alongside, not replacing, PR-AUC — high base rate documented) |
| N-06 | **Arrival-speed estimate** ("when supported") | §5D | add to stage-22 outputs where the propagation model yields it |
| N-07 | **CME-associated solar-wind disturbance expectation** | §7 head, §10.7 | derived output joining stage-22 arrival predictions with the L1 forecast |
| N-08 | Rate-of-change features; active-region/coronal-hole features | §3 | rate-of-change is cheap (new experiment → pre-register); AR/CH needs a new catalogue — document as limitation if not acquired |
| N-09 | Hyperparameter tuning | §6 | optional; only if time remains after N-01…N-07 (pre-registered, validation-only) |
| N-10 | AIA degradation correction (aiapy) | §2 | optional; installing it changes AIA inputs → would invalidate committed AIA results; keep as documented limitation (G-02) unless re-running the AIA line |

## 3. Input-to-output implementation plan (prompt §9)

| Chain step | State today | Step that completes it |
|---|---|---|
| Raw datasets | OMNI, AIA 193/211, DONKI, CDAW on disk; **coronagraph absent** | S-05…S-07 (N-01) |
| Data validation | stage 12 quality report + download manifests | S-06 (coronagraph manifest/validation joins it) |
| Data preprocessing | OMNI/AIA/CME done | S-06, S-08 (coronagraph FITS → features) |
| Timestamp alignment | merge_asof + causality checks done | S-08 (coronagraph join) |
| Feature engineering | OMNI/AIA/CME done; rate-of-change and coronagraph missing | S-04 (rate-of-change), S-08 (coronagraph features) |
| Training sample generation | done for all current tasks | S-09 (Task C samples), S-11 (multimodal samples) |
| Train/val/test splitting | done, frozen | reuse everywhere (no new split) |
| Model training | trees/deep/fusion done; CNN-LSTM, Task C, multimodal missing | S-03 (CNN-LSTM), S-09 (Task C), S-11 (multimodal) |
| Model validation | validation-MAE-only selection (DEC-006) done | reuse |
| Model testing | test read once per experiment done | reuse |
| Model comparison | done for current model set | S-10 (add CNN-LSTM + Task C columns) |
| Best model selection | done | S-10, S-12 |
| Multimodal fusion | OMNI+AIA only | S-11 (N-04) |
| Final predictions | SW + occurrence + parameters + arrival done | S-09, S-11, S-13 (disturbance) |
| Evaluation | metrics done except accuracy/confusion/MedAE/arrival speed | S-10 (N-05), S-13 (N-06/N-07) |
| Scientific visualizations | figure_index.json pipeline done | S-14 (new figures join the index) |
| Research documentation | reports current at DEC-067 | S-14, S-15 (cascade + completion) |

## 4. Steps (one by one — deadline 2026-12-20)

| # | Step | Closes | Due | Status |
|---|---|---|---|---|
| S-01 | Write this audit + plan; commit | — | 07.12 | done (this file) |
| S-02 | Pre-register **DEC-068** (stage 44: Task C + classification metrics) and implement `scripts/44_earth_directed.py` + tests | N-02, N-05 | 07.12 | pending |
| S-03 | Run stage 44; verify metrics; report cascade `21→27→30` if claims change | N-02, N-05 | 08.12 | pending |
| S-04 | Pre-register **DEC-069** (stage 45: CNN-LSTM in the deep comparison) + implement + run | N-03 | 08.12 | pending |
| S-05 | Coronagraph source prototype: probe SOHO/LASCO and STEREO archive URLs, measure file size/rate, fix the bounded scope (cadence, window, instruments) | N-01 | 09.12 | pending |
| S-06 | Pre-register **DEC-070** (coronagraph acquisition scope) + acquire with manifest + verify (throttled, resumable) | N-01 | 10–12.12 | pending |
| S-07 | `scripts/46_coronagraph_features.py`: FITS read/validate, preprocessing, chronological sequences, feature table | N-01, §2/§3 | 13.12 | pending |
| S-08 | Re-run stage 22 with coronagraph features added (arrival model comparison) | §5D input | 14.12 | pending |
| S-09 | Pre-register **DEC-071** + stage 47: **integrated multimodal model** (OMNI + AIA + CME catalogue + coronagraph; attention; five heads) vs individual models | N-04 | 15–16.12 | pending |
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
