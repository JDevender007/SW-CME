# Changelog

Notable changes, in [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
format. Provenance: no git tags exist, so `2.0.0` (from `pyproject.toml`) is
dated at the last v2 commit (`31a17f3`, 2026-12-01); history starts 2026-11-24
with the v2 rebuild, and pre-v2 artefacts are disclosed in `DEC-003` (frozen
pre-v2 code under `omniweb/`, `archive/`, `DEC-011`). Every entry maps to a
commit in `git log` and/or a row in `docs/DECISION_LOG.md`.

## [Unreleased]

### Added

* Stage 42, the AIA field-of-view probe (`DEC-061`/`DEC-063`): stages 34 to 41 always fed the encoder the full disk while varying cadence, window, resolution, centring, source instant, pairing and branch capacity, so field of view was the one input-side candidate left untested; this stage crops instead - the central 64x64 of the same frame (offset 32 px, i.e. the central 512x512 of the raw 1024x1024 at 2.00x the linear resolution over the central quarter-area, block-averaged to the same 64x64 pixel count), derived by slicing the committed `aia_images_6h_128.npz` spatial axes with `dates` untouched. Both image arms share one model kind and 63,121 parameters (38,288 in the branch), identical by construction with an abort if they differ, so `crop - align_fc` holds capacity fixed. Three arms (`tabular` / `align_fc` / `crop`) on one row set, 120 fits; launched concurrently with stage 41's tail on the shared RTX 3050 (08:04:55 → 08:40:50 UTC, 35.9 min wall), disclosed in the artefact per `DEC-061`. Result: field-of-view effect against the full disk at identical capacity, 1 material win(s) and 5 material loss(es) of 20 tasks (Np rejected); against tabular, 0 material win(s) and 11 material loss(es) (rejected for \|B\|, Vsw, Np) - the third branch of `DEC-061`'s precedence rule, so field of view joins capacity as measured and excluded. Both anchors reproduce stage 40 over 80 matched fits at max \|dMAE\| 7.11e-15 with 0 index rows differing, even under concurrent execution. Artefacts: `results/exp_29_aia_fov/{aia_fov.csv,aia_fov.json}` and `reports/AIA_IMAGE_FOV.md`; claims `C-217`/`C-218`; stage 30 attests coverage as **K-22**.
* Stage 41, the AIA capacity probe (`DEC-060`/`DEC-062`): stage 40's report closed with encoder capacity named as the first limit to remove - every stage from 34 to 40 ran the same 38,288-parameter branch - so this stage re-asks the content question through a `fusion_wide` branch (32/64 channels, 128-wide embedding; 151,328 branch / 184,353 total parameters, 3.95x the branch) registered in `MODEL_KINDS`. Four arms (`tabular` / `align_fc` / `wide` / `wide_shuffle`, the last reusing stage 40's permutation unchanged) on one row set, 160 fits, 68.4 min of training on `cuda`; the final 11 fits overlapped stage 42's launch (8.3 min), disclosed in the row. Result: content probe at width against the identical-capacity shuffled arm, 1 material win(s) and 11 material loss(es) of 20 tasks (Vsw, \|B\|, Np rejected) - the wider branch made it worse; against tabular, 0 material win(s) and 9 material loss(es); the `wide - align_fc` manipulation check (measured, deliberately not classified) gives 1/5. Both anchors reproduce stage 40 over 80 matched fits at max \|dMAE\| 7.11e-15, so capacity is excluded as the explanation for the flat image result. Artefacts: `results/exp_28_aia_capacity/{aia_capacity.csv,aia_capacity.json}` and `reports/AIA_IMAGE_CAPACITY.md`; claims `C-215`/`C-216`; stage 30 attests coverage as **K-21**.
* Stage 40, the AIA content probe (`DEC-058`/`DEC-059`): stages 34 to 39 changed cadence, temporal window, resolution, centring and source instant while always keeping the row reading the frame that belongs to it, so none of them could say whether the frame's *content* carries usable signal; this stage keeps every frame and destroys only the row-to-frame pairing, permuted within each split from a fixed seed with the frame multiset preserved exactly, both image arms sharing one model kind and 63121 parameters. Three arms (`tabular` / `align_fc` / `shuffle`) on one row set, 120 fits, 40.6 min on `cuda`. Result: Content probe (correctly paired against shuffled): 0 material win(s) and 6 material loss(es) of 20 tasks (rejected for Vsw); against the tabular baseline with rows and capacity held fixed, 0 material win(s) and 7 material loss(es) (rejected for \|B\|, Vsw). Artefacts: `results/exp_27_aia_content/{aia_content.csv,aia_content.json}` and `reports/AIA_IMAGE_CONTENT.md`; claims `C-213`/`C-214`; stage 30 attests coverage as **K-20**.
* Stage 39, the AIA launch-time association (`DEC-056`/`DEC-057`): stages 34 to 38 took every frame at the point estimate `1 AU/v(t)` or a fixed centring of it, which is uncertain by days because the speed is measured at L1; this stage takes the frame at the observed launch time of an ENLIL run associated through a Sun-to-Earth shock arrival, requiring `modelCompletionTime <= t` and `startTime <= t` at the forecast instant with the window on `t + h`, and changes nothing else, both image arms sharing one model kind and 63121 parameters. Three arms (`tabular` / `align_fc` / `align_launch`) on one row set, 120 fits, 50.2 min on `cuda`. Result: Against the tabular baseline the launch-time arm gives 0 material win(s) and 7 material loss(es) of 20 tasks (largest loss +10.57 % of MAE), rejected for \|B\|, Vsw; against the point-estimate alignment with rows and capacity held fixed, 1 material win(s) and 2 material loss(es), so no parameter reaches the two-win threshold. Artefacts: `results/exp_26_aia_launch/{aia_launch.csv,aia_launch.json}` and `reports/AIA_IMAGE_LAUNCH.md`; claims `C-211`/`C-212`; stage 30 attests coverage as **K-19**.
* Stage 38, the AIA association ablation (`DEC-054`/`DEC-055`): stages 34 to 37 centred every frame on `t - 1 AU/v(t)`, which is exactly `h` hours early for a target at `t + h`; this stage re-centres each row on `t + h - 1 AU/v(t)` - causal because the propagation delay is at least 38.1 h against a 24 h horizon - and changes nothing else, both image arms sharing one model kind and 63121 parameters. Three arms (`tabular` / `align_now` / `align_fc`) on one row set, 120 fits, 35.9 min on `cuda`. Result: Against the tabular baseline the corrected arm gives 0 material win(s) and 7 material loss(es) of 20 tasks (largest loss +6.17 % of MAE), rejected for \|B\|, Vsw; against the current alignment with rows and capacity held fixed, 2 material win(s) and 2 material loss(es) (kept for Vsw). Artefacts: `results/exp_25_aia_association/{aia_association.csv,aia_association.json}` and `reports/AIA_IMAGE_ASSOCIATION.md`; claims `C-209`/`C-210`; stage 30 attests coverage as **K-18**.
* Stage 37, the AIA resolution ablation (`DEC-052`/`DEC-053`): stages 34 to 36 fed the encoder 64x64 block means of a 4096x4096 full-disk frame; this stage quadruples the pixels and changes nothing else, running the first convolution at stride 4 on 128x128 and stride 2 on 64x64 so the feature map is 32x32 either way and both arms have 63121 parameters. Three arms (`tabular` / `res64` / `res128`) on one row set, 120 fits, 46.6 min on `cuda`. Result: Against the tabular baseline the 128 px arm gives 0 material win(s) and 8 material loss(es) of 20 tasks (largest loss +8.06 % of MAE), rejected for \|B\|, Vsw; against the 64 px arm with rows and capacity held fixed, 0 material win(s) and 3 material loss(es), so no parameter reaches the two-win threshold. Artefacts: `results/exp_24_aia_resolution/{aia_resolution.csv,aia_resolution.json}` and `reports/AIA_IMAGE_RESOLUTION.md`; claims `C-207`/`C-208`; stage 30 attests coverage as **K-17**.
* Stage 36, the AIA temporal-window ablation (`DEC-050`/`DEC-051`): stages 34 and 35 aligned each row to a single frame at `t - 1 AU/v(t)`, a point estimate of launch time; this stage gives the encoder the 3 most recent frames at or before the same instant and mean-pools their embeddings, so the stack has the same parameter count as the single frame. Three arms (`tabular` / `single` / `stack`) on one row set, 120 fits, 54.1 min on `cuda`. Result: Against the tabular baseline the 3-frame stack gives 0 material win(s) and 9 material loss(es) of 20 tasks (largest loss +8.64 % of MAE), rejected for \|B\|, Vsw, Np; against the single frame with the branch held fixed, 1 material win(s) and 2 material loss(es), so no parameter reaches the two-win threshold. Artefacts: `results/exp_23_aia_window/{aia_window.csv,aia_window.json}` and `reports/AIA_IMAGE_WINDOW.md`; claims `C-205`/`C-206`; stage 30 attests coverage as **K-16**.
* Stage 35, the AIA cadence ablation (`DEC-049`): stage 34's own stated limitation - one frame per day, so a 6 h and a 24 h target align to the same image - is removed and tested rather than argued about. Three arms share one row set: `tabular` (64 features, no imagery), `daily` (fusion, daily corpus) and `six_hourly` (identical branch, 6-hourly corpus).
  The 6-hourly cache holds 22,540 frames (2010-05-13 → 2026-01-10, four per day per wavelength) against 5,625 daily frames; rows kept 57,969/26,280/52,839.
  120 fits, 32.0 min on `cuda`. The `daily` arm re-fits stage 34's `fusion` arm on the same rows and agrees with it to 7.1e-15 of MAE over 40 matched fits, so the cadence comparison is like-for-like. A second full run at the same commit was compared cell by cell: every metric was bit-identical, only the wall-clock `train_seconds` moved.
  Result: against tabular, 0 material win(s) and 7 material loss(es) of 20 tasks (largest loss +7.60 % of MAE); cadence against the daily image, 2 material win(s) and 0 material loss(es). So cadence recovers part of the daily arm's damage without repairing it: the wins do not cluster on a parameter, no parameter reaches the two-win threshold, and the image input stays rejected. By parameter, versus tabular: |B| 0 wins/3 losses, Bz 0 wins/0 losses, Vsw 0 wins/4 losses, Np 0 wins/0 losses; versus daily: |B| 1 wins/0 losses, Bz 0 wins/0 losses, Vsw 1 wins/0 losses, Np 0 wins/0 losses.
  Artefacts: `results/exp_22_aia_cadence/{aia_cadence.csv,aia_cadence.json}` and `reports/AIA_IMAGE_CADENCE.md`; claims `C-203`–`C-204`; stage 30 attests coverage as **K-15**.
* Stage 34, SDO/AIA images as a direct model input (`DEC-048`): 193 Å and 211 Å
  frames are block-averaged 1024×1024 → 64×64, log1p-scaled and passed through a
  38,288-parameter convolutional branch fused with the 64 tabular features, and
  compared against the identical network without that branch on the same rows,
  seeds and 30-epoch budget. 80 fits, 18.1 min on CUDA. Result: 0 of 20 tasks
  improve by a material amount and 7 degrade materially (Vsw 0 wins/4 losses,
  |B| 0/3; Np and Bz stay inside the floor), largest loss +17.15 % of MAE.
  Artefacts: `results/exp_21_aia_image/{aia_image.csv,aia_image.json}` and
  `reports/AIA_IMAGE_INPUT.md`; claims `C-200`–`C-202`; stage 30 attests
  coverage as **K-14**.
* Stage 33, the accuracy ceiling (`DEC-047`): the 90 %-at-every-horizon question
  is answered by measurement instead of tuning. For all 20 tasks the stage scores
  persistence, the linear optimum on all 64 features (ridge), a capacity-heavy
  non-linear reference (histogram gradient boosting) and the stage-14 selected
  model on the frozen test split, and adds training-size saturation curves on
  four representative tasks. R² ≥ 0.90 is reached by 3 of 20 tasks (Vsw 1 h
  0.9825, Vsw 3 h 0.9464, |B| 1 h 0.9326); the smallest miss is 0.0081 and the
  median gap 0.4373. The linear optimum matches or beats the shipped model in
  8 of 20 tasks and the capacity-heavy reference beats both in 0 of 20. Artefacts:
  `results/exp_20_ceiling/{ceiling.csv,ceiling.json,saturation.csv}` and
  `reports/ACCURACY_CEILING.md`; claims `C-198`/`C-199` are regenerated from the
  JSON by stage 21 and verified by stage 27; stage 30 attests coverage as
  **K-13**.
* One-command quality gate `scripts/check_all.py` (lint + types + 77 tests) and
  GitHub Actions CI running the same three gates on Python 3.12 and 3.13
  (`55782c7`, `e0c82e4`, `DEC-042`).
* Contributor set: `CONTRIBUTING.md`, `CHANGELOG.md`, `SECURITY.md`,
  `docs/RUNBOOK.md` (`55782c7`).
* Pull-request checklist as a template, and two issue templates (bug report,
  documentation/evidence defect) that ask for the stage label, log path and
  settling artefact (`.github/`).
* `.gitattributes`: LF in the index and in every working tree, binary pins for
  the artefact types; the index needed no renormalisation (it was already LF).
* Stage 30 attests the static gates: check **K-12** runs `ruff check .` and
  `mypy src/vssc_sw` and records both in
  `results/exp_17_completion/static_gates.json` (`DEC-043`). The CI test job
  also prints the coverage table, informational only.
* Reproducibility is a check, not a claim: `scripts/compare_results.py` (logic in
  `src/vssc_sw/v2/repro.py`, `DEC-044`) parses the working tree and a git
  revision and reports every cell that differs, counting run-time metadata
  separately instead of crediting it as reproduction.
* `tests/test_artefact_integrity.py`: committed artefacts must be strict JSON
  (`NaN`/`Infinity` are Python extensions, not JSON), `skill_score` must not
  return `NaN` merely because the reference series has gaps (`COR-11`), and the
  decision range that stage 21 writes into `README.md` must match
  `docs/DECISION_LOG.md`.
* Measured reproducibility of tree training (`DEC-045`): a stage-14 re-fit
  reproduced LightGBM and XGBoost bit-for-bit (80 of 80 records) and
  scikit-learn forests to within 2.8e-13 relative, with no value changing at 4
  significant digits and no task selection flipping. The check is
  `compare_results.py --tolerance 1e-12` for the ensemble stages.
* CI is live: the workflow ran green on GitHub on 2026-12-03 (run `47070137422`) on
  both 3.12 and 3.13 - all four jobs, including `Install runtime + dev tools`, so the
  pinned versions are proven to have wheels for both interpreters. `README.md` carries
  the live badge, emitted by the stage-21 generator rather than edited by hand.
* Tree training has an explicit, measured device setting (`DEC-046`):
  `config/paths.yaml` carries `compute.tree_device` (shipped `cpu`),
  `vssc_sw.config.tree_device()` validates it, probes CUDA with a real one-round
  XGBoost fit and falls back to `cpu` with a message when the device is unusable,
  and stage 14 records the device and xgboost version in
  `results/exp_03_trees/summary.json` (host-specific values such as CPU count are
  excluded on purpose, so a re-run elsewhere does not read as drift). The GPU path
  was measured on the real
  Vsw +1 h task and rejected: 1.1x faster, 0.85 % worse validation MAE, and only
  40 of stage 14's 120 fits are XGBoost at all. `tests/test_compute_device.py`
  pins the config, the normalisation, the error case and the wiring.

### Changed

* ruff, mypy and coverage configuration live in `pyproject.toml`; the live tree
  now passes `ruff check .` (149 findings before) and `mypy src/vssc_sw`
  (38 errors before) (`55782c7`, `DEC-042`).
* Minimum Python is 3.12, the floor of the pinned numpy and xgboost
  (`DEC-042`).
* Suite coverage is measured and documented (33 % of `src/vssc_sw`, 2,639
  statements) and deliberately **not** gated: the package is mostly pipeline
  code exercised end to end, so a percentage threshold would only reward test
  padding. `.gitignore` now covers `.coverage`, `htmlcov/` and the tool caches.

### Fixed

* An unescaped `|` in two claim rows (`C-202`, `C-204`: `|delta MAE|`) split the
  markdown table into 11 columns, and stage 27 still reported `drifted 0` because
  the same renderer produced the same broken row on both sides. Escaping it fixes
  the table, and the verifier now counts columns: `n_bad_shape` fails the stage and
  `K-02` requires it to be 0. The same check found four `DECISION_LOG` rows that
  did not match their 7-column header (`DEC-041` maths pipes, `DEC-047`/`048`/`049`
  with the body pasted whole into the Decision cell); all four are repaired and
  `tests/test_artefact_integrity.py` now fails if any DEC row drifts from the header.
* `.gitignore`'s `models/` pattern also matched the source package
  `src/vssc_sw/models/`, so six v1 model modules were untracked, absent from
  any clone and invisible to ruff, which honours `.gitignore` (`55782c7`,
  `COR-09`).
* A 3.12-only f-string in `scripts/21_reports_v2.py` (a SyntaxError on import)
  and B023 loop-variable capture in `omniweb.py` and `scripts/18_aia_gate.py`,
  both surfaced by the new lint gate (`55782c7`, `DEC-042`).
* `scripts/download_status.py` raised `IndexError` when the manifest was empty,
  and nine tests failed on a fresh clone because they assumed gitignored data;
  both were found by running the gate in a clean clone (`e0c82e4`, `COR-10`).
* Stage 13's artefacts were still the ones written at `7dd12d9`, the first v2
  commit: 180 baseline `NaN` skill values left behind by a `skill_score` that has
  since been fixed, 40 per-model files missing the later `residual_target` field,
  and two files that called themselves JSON but were rejected by a strict parser.
  Re-running stage 13 at HEAD reproduced every metric bit-identically and
  corrected only the skill column; stages 20/21/27/30 were regenerated downstream
  (`COR-11`, `DEC-044`). No reported number, figure or ledger row moved.
* CI would have failed on a torch-less host: the deep-unit test called
  `deep.train_one` without `pytest.importorskip`, so it raised `ImportError` instead
  of skipping - and torch is a stage-32 optional that CI never installs. Running the
  advertised 3.12 floor also surfaced two stub-dependent typing defects: a
  `conformal_level` annotated `tuple[float, int]` while returning ints (so an ndarray
  was indexed with a float), and a `type: ignore` that older matplotlib stubs report
  as unused, which `warn_unused_ignores` turns into an error (`COR-12`). Measured
  after the fix: 3.12 gate green in a data-less clone (45 passed, 32 skipped), 3.13
  gate green in the full tree (77 passed). `DEC-045` was also moved back inside the
  decision table, where it belongs.
* The artefact manifest claimed to pin every model and prediction file while
  covering 661 of them: the 304 deep-v2 prediction parquet files
  (`results/predictions/v2/deep/`, 152 fits x 2 splits) were absent from the
  working tree when it was generated, so claim `C-189` counted 497 predictions
  instead of 801. The 2026-12-03 full-chain re-run wrote all 152 deep fits and
  their predictions, stage 26 re-hashed **965 files (164 models + 684 v2 and 117
  v1 predictions, 20.05 GB)**, and stage 21 regenerated `C-189` from that
  manifest so row and files agree again (`COR-13`).

## [2.0.0] - 2026-12-01

### Added

* Leakage-controlled v2 dataset build (stage 12), persistence/linear/tree
  baselines (stage 13) and the CME task stages, with the src-layout package
  `src/vssc_sw` and the governance documents (`7dd12d9`, 2026-11-24).
* Tree/linear model training and validation selection (stage 14), CME
  occurrence (15) and CME parameter attribution (16) tasks, uncertainty and
  calibration (17), the AIA cadence gate (18) and the geomagnetic ablation
  (19) (`4ff47cd`, 2026-11-25).
* AIA seed-robustness stage `18b` registered in the orchestrator
  (`b92da11`, 2026-11-25).
* Figures (stage 20) and artefact-rendered reports (stage 21): every document
  under `reports/` is generated from files in `results/`, nothing quoted by hand
  (`4ff47cd`).
* CME arrival (22), CME-aware forecasting (23), three-seed robustness (24),
  extreme-event analysis (25) and the sha256 artefact manifest (26)
  (`f5730bf`, 2026-11-26).
* Machine verification of the claim ledger (stage 27, `DEC-034`),
  leave-one-family-out feature ablation for Vsw (stage 28, `DEC-035`) and
  model-choice sensitivity (stage 29, `DEC-036`) (`60ab6d9`, `ce89851`,
  `c1d43fc`, 2026-11-26/27).
* 6-hourly AIA acquisition tooling: `scripts/download_aia_6h.py`,
  the pause-and-resume supervisor `scripts/resume_aia_6h.py` and the read-only
  status view `scripts/download_status.py` (`e3d8f90`, 2026-11-28, `DEC-037`).
* Machine-verified completion report (stage 30) that runs the test suite,
  recomputes every attestation from the artefacts and writes
  `reports/PROJECT_COMPLETION_REPORT.md` (`b6f9fe9`, 2026-11-29, `DEC-038`).
* NASA DONKI CME catalogue acquisition (`scripts/download_donki.py`,
  98/98 chunks, 9,003 records) (`ed52bb4`, 2026-11-29, `DEC-039`).
* CDAW-to-DONKI catalogue cross-check (stage 31, `DEC-041`) and the
  pre-registered deep-model stage 32 (GRU/LSTM/TCN/Transformer, `DEC-040`),
  both rows dated 2026-11-29 (`46fa1f2`, committed 2026-11-30).
* Orchestrator `scripts/run_all_v2.py` with `--from`, `--only` and `--dry-run`.

### Changed

* The v2 master prompt became the governing protocol and v1 is superseded
  (`DEC-001`, 2026-11-24); `src/vssc_sw/` stays the canonical package name
  (`DEC-002`).
* Geomagnetic indices (Kp, Dst, Ap, Ae, Kpx10) are excluded from the default
  64 causal features and appear only in the ablation (`DEC-005`); dataset
  semantics renamed to A = OMNI, B = AIA, C = OMNI+AIA (`DEC-007`).
* Model selection moved to validation only, with test evaluated once per
  finalised fit (`DEC-006`).
* Artefacts became portable: dataset, model and figure paths are stored
  project-relative and no artefact carries a drive letter (`DEC-030`,
  `DEC-033`).
* The 6-hourly AIA corpus was placed in its own directories so the daily
  extractor cannot mix four observations per date into the daily set
  (`DEC-037`).
* `run_all_v2.py --from` resumes in execution order, so re-running after a
  failure regenerates the figures and reports that follow it (`DEC-031`,
  `f5730bf`).

### Fixed

* Purge of `max(horizon)` rows at every split boundary, after audit finding
  D-01 showed targets crossing into the next split (`DEC-004`).
* `.bfill()` removed from the v2 AIA alignment path; forward-fill plus a
  neutral 400 km/s default instead (`COR-04`).
* Stage-14 candidate ranking measured on differing row sets: stage 29
  re-ranks on the rows all six candidates cover, and the caveat is reported
  instead of re-running (`COR-05`).
* 6-hourly manifest flush losing rows to concurrent readers (`c5b6360`,
  2026-11-29, `DEC-037`).
* Completion-report gap G-02 wording corrected to match what the checks
  actually import (`8d96a7b`, 2026-11-29).
* Stage 32 scored standardised network outputs against unscaled targets; the
  fix inverts the train scaler in both early stopping and metrics, persists
  the scaler in every fit record, adds a regression test, and quarantines the
  whole first run (`46fa1f2`, 2026-11-30, `COR-08`).

### Governance

* `docs/DECISION_LOG.md` created and maintained append-only, `DEC-001` through
  `DEC-042`, plus the Corrections queue `COR-01` through `COR-10`.
* `docs/CLAIM_LEDGER.md` with parts A-C hand-maintained and part D
  auto-generated by stage 21 and machine-verified by stage 27 (`DEC-034`);
  claims run `C-001` to `C-197`.
* Figure contract: 300-DPI PNG + vector PDF + source CSV for all 20 figures,
  indexed by `results/exp_09_figures/figure_index.json`.
* Accuracy policy for imbalanced classification (`DEC-010`), negative results
  reported rather than tuned away (`DEC-022`, `DEC-024`), three-seed gate for
  reported gains (`DEC-028`, `DEC-035`), sha256 manifest for every model and
  released prediction table (`DEC-030`).
* Quarantine convention for invalid output: files are moved, never deleted,
  and stay auditable with a README (`COR-08`).
* Final state: `python scripts/run_all_v2.py` completes with every gate green
  (`31a17f3`, 2026-12-01).
* `tests/test_artefact_integrity.py` also asserts that the completion report's
  decision count (attestation A-001) matches `docs/DECISION_LOG.md`, and stage 30
  refreshes its governance attestations before running the suite so that check
  cannot deadlock the stage that regenerates the artefact.
