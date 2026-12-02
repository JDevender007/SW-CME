# Contributing

This is a research repository: a leakage-controlled solar-wind / CME forecasting
pipeline (Python 3.13, src-layout package `src/vssc_sw`, version 2.0.0). There is
no website, dashboard, API or app. Contributions are research code, scripts, tests
and documents. Read `PROJECT_GUIDE.md` first for the stage map.

## 1. Set up the shared Python environment

One shared Python environment serves every project on this machine. Never create a
per-project `.venv`, and never `pip install` into one.

* Interpreter: Python 3.13 (the versions in `requirements.txt` are the ones the
  reported results were produced with).
* Install into the shared environment:
  `python -m pip install -r requirements.txt`
  (`requirements.txt` is fully pinned; `environment.yml` is the conda equivalent,
  environment name `isw-cme`.)
* Check what you already have before installing anything:
  `python --version` and `python -m pip show <package>`
* `data/raw/`, `models/`, `results/predictions/` and `results/figures/` are
  gitignored. A fresh copy of the repository does not contain them; restore them
  from your own archive before running the pipeline.

## 2. The single verification command

```
python scripts/check_all.py
```

Runs every gate and exits 0 only if all pass:

| Gate | Command | What it must show |
|---|---|---|
| `lint` | `ruff check .` | `All checks passed!` |
| `types` | `mypy src/vssc_sw` | `Success: no issues found` |
| `tests` | `pytest tests -q` | `76 passed` |

`--only lint` (or `types`, `tests`) runs one gate; `--list` prints the commands.
The same three commands run in `.github/workflows/ci.yml` on Python 3.12 and 3.13,
so a green local run means a green build. CI has no dataset: tests that need
`data/processed/` or the raw corpus skip themselves, and the deep-stage network
test skips when torch is absent (`pytest.importorskip`).

`archive/` and `reports/project_audit/` are excluded from linting because they are
frozen evidence (DEC-011) and are never edited. There is no enforced formatter:
the codebase is not `ruff format`-ed, and adopting that would rewrite 77 files
under the frozen-result commits - a separate decision if it is ever wanted.

Coverage is measured but not gated:

```
python -m coverage run -m pytest tests -q
python -m coverage report
```

On the full tree it reports 33 % of `src/vssc_sw` (2,639 statements, 1,705 of
them not executed). That is the honest figure for a contract suite: most of the
package is pipeline code exercised end to end by `run_all_v2.py` and attested by
stage 30, not by unit tests. A percentage threshold here would reward tests
written for the number rather than for an invariant, so none is set.

Stage 30 runs the test suite inside the pipeline and fails the run if it is red.

## 3. The stage pipeline

`scripts/run_all_v2.py` runs each stage as a separate process, in this order:

```
12 13 14 15 16 17 18 18b 19 22 23 24 25 26 28 29 31 32 20 21 27 30
```

* Stages 22-29 and 31-32 run before 20-21 because figures and reports read them.
* Stage 21 renders every report and ledger Part D from the artefacts.
* Stage 27 re-renders Part D and fails the run if `docs/CLAIM_LEDGER.md` drifted.
* Stage 30 executes last and attests every artefact plus the test suite.

Commands (all flags verified in `scripts/run_all_v2.py`):

```
python scripts/run_all_v2.py              # full run
python scripts/run_all_v2.py --from 14    # resume at stage 14 (execution order)
python scripts/run_all_v2.py --only 18b   # one stage (labels, not numbers)
python scripts/run_all_v2.py --only 27 30 # verification only
python scripts/run_all_v2.py --dry-run    # print the plan, run nothing
```

A single stage can also be run directly: `python scripts/14_train_trees_v2.py`.

## 4. Code style

* Plain ASCII in new files, US English, no emoji. (Existing documents from the
  earlier phases contain UTF-8 symbols; leave them as they are.)
* Resolve every path through `vssc_sw.config.paths()`, which reads
  `config/paths.yaml`. Never hardcode a drive path such as `E:\...`, and never
  write a drive letter into an artefact: manifests, figures and reports store
  project-relative POSIX paths (DEC-030, DEC-033).
* Keep the surrounding style: module docstrings that explain *why*, type hints,
  `from __future__ import annotations`, fixed seeds (`run.seed: 42`), and stages
  that read rather than rewrite.
* Line endings: `.gitattributes` checks out LF in every working tree, on every
  OS. Do not commit CRLF and do not set `core.autocrlf` per clone.
* Do not commit binaries: `*.parquet`, `*.joblib`, `*.pkl`, `*.h5`, `*.pt`,
  `*.pth`, `/models/` and `data/raw/` are gitignored on purpose.
* Stages must be idempotent and resumable: they re-derive their own output
  directory and never delete data or models. Invalid output is quarantined, not
  removed (see `docs/RUNBOOK.md`).

There are no commit hooks. `python scripts/check_all.py` is the gate, it is the
same command CI runs, and it takes about 90 seconds, so run it before you push.
(No pre-commit config is shipped: pre-commit 4.x cannot be installed on the
pinned interpreter here - one of its dependencies fails to build - and shipping
a hook file that has never run would be worse than shipping none.)

torch is needed only by stage 32 and is deliberately not pinned in
`requirements.txt` (the wheel follows the CUDA toolkit); see the
"Optional: torch for the deep stage" note in `docs/RUNBOOK.md`.

### Reproducibility is checked, not asserted

```
python scripts/compare_results.py                   # working tree vs HEAD
python scripts/compare_results.py --against 31a17f3 # vs an older revision
python scripts/compare_results.py --path results/exp_03_trees
```

The tool parses both sides and compares every scientific number, so line
endings, key order and float formatting cannot hide a change. Run-time metadata
(`train_seconds`, `generated_utc`, ... in `src/vssc_sw/v2/repro.py`) is counted
and printed but never credited as reproduction, because wall-clock time cannot
reproduce by construction.

Multi-threaded ensemble stages are reproducible **at the precision they are
reported**, not always bitwise (DEC-045): a measured stage-14 re-fit was exact for
LightGBM and XGBoost (80 of 80 records) and differed by at most 2.8e-13 relative
in scikit-learn's forests, with no value changing at 4 significant digits and no
selection flipping. Use `--tolerance 1e-12` for stages 14, 22-26 and 32; the exact
default stays in force everywhere else.

The rule that follows (DEC-044): **a committed artefact must be regenerable at
the commit that ships it.** If you change a writer, re-run its stage and commit
the regenerated artefact in the same change - otherwise the tree ships evidence
from an older revision, which is what COR-11 found in `results/exp_02_baselines/`.
`tests/test_artefact_integrity.py` enforces the other half of the rule: a
committed artefact must be strict JSON, so `NaN` and `Infinity` (Python
extensions, not JSON) fail the suite instead of lurking in a file that calls
itself `.json`.

## 5. Evidence labels

Every claim carries one label from `docs/CLAIM_LEDGER.md`. How they are used here:

| Label | Meaning in this repository |
|---|---|
| `[VERIFIED-CODE]` | established by reading the code that implements it |
| `[VERIFIED-DATA]` | established from the data files themselves (hashes, row counts, scans) |
| `[VERIFIED-MODEL]` | established from a saved model artefact |
| `[VERIFIED-RESULT]` | established from a computed result file (metrics JSON/CSV) |
| `[LITERATURE]` | taken from a cited published source |
| `[INFERRED]` | reasoned from verified facts, not directly measured |
| `[ASSUMED]` | an assumption this project has not established |
| `[NOT-AVAILABLE]` | the evidence does not exist or cannot be obtained |

## 6. The claim-ledger rule

No claim may appear in any report, figure caption, README line or paper draft
unless `docs/CLAIM_LEDGER.md` has a row for it. A number with no ledger row does
not exist for publication purposes.

* Parts A-C are hand-maintained; `PENDING` rows register work not yet run.
* Part D (the section headed `## Part D`, marked "auto-generated by stage 21")
  is generated by stage 21 from the artefacts and machine-verified by stage 27
  (DEC-034). Never hand-edit Part D: your edit is overwritten by the next run,
  and stage 27 fails.
* Never quote a metric from prose; quote the artefact path the row cites.

## 7. The decision-log rule

`docs/DECISION_LOG.md` is append-only. Never overwrite or reword an existing
DEC row; supersede it with a new row and keep the history.

Pre-registration: a row that fixes a protocol (splits, labels, architectures,
seeds, tolerances, claim rules) must exist in the log **before** any
implementation code for it is written. See DEC-040 and DEC-041 for the pattern:
the design is recorded first, the code lands afterwards, and the later result
cites the row.

Documentation defects that are found after the fact go into the
**Corrections queue** table at the bottom of the same file (COR-01 ... COR-10 so
far): append the next `COR-NN` row with the defect, the resolution and its status.

## 8. Hard rules

* Never fabricate records, labels, metrics or citations.
* Never feed future data to the model; no feature may read past the forecast time.
* Never tune on the test set; model selection uses validation only (DEC-006).
* Chronological splits only, from `configs/splits.yaml` - never shuffle.
* Never split an event across train/test (purge at every split boundary, DEC-004).
* Never report accuracy alone for an imbalanced classification task (DEC-010).
* Never claim a multimodal gain without an ablation and a significance test
  (DEC-016, DEC-040).
* Never describe an uncertainty interval as a guarantee; report measured coverage
  (DEC-024).
* Never quote a number that has no row in the claim ledger.
* Never hardcode a drive path; use `config/paths.yaml`.
* Never write an API key into any file in this repository (see `SECURITY.md`).
* Never delete raw data or trained models; quarantine instead (see `docs/RUNBOOK.md`).
* Every figure ships as 300-DPI PNG + PDF + source CSV, registered in
  `results/exp_09_figures/figure_index.json`.

## 9. Pull-request checklist

The checklist below is also `.github/PULL_REQUEST_TEMPLATE.md`, so a PR opens with
it already in place.

1. `python scripts/check_all.py` passes before and after your change (lint, types,
   and 76 tests).
2. No new lint finding and no new type error: the gate above is the check, not a
   per-file eyeball.
3. Every new or changed number has a row in `docs/CLAIM_LEDGER.md`, and Part D is
   still what stage 21 would generate (`python scripts/27_verify_claims.py`).
4. Any protocol change has a new DEC row appended with today's date, written
   before the code it governs.
5. Splits, seeds and embargo rules in `configs/splits.yaml` are untouched, and
   nothing in your change selects on test.
6. No hardcoded drive paths, no absolute paths in artefacts; everything resolves
   through `config/paths.yaml`.
7. No secrets: no API key, token or password in any file, log, manifest or diff.
8. New figures are 300-DPI PNG + PDF + source CSV and appear in
   `results/exp_09_figures/figure_index.json`.
9. No raw data or model file deleted; bad output quarantined with a README and a
   row in `reports/project_audit/FILE_MOVEMENT_LOG.csv`.
10. Docs updated where behaviour changed; files regenerated by stage 21
    (`README.md`, `PROJECT_GUIDE.md`, `docs/CLAIM_LEDGER.md`, `docs/DATA_SOURCES.md`,
    `docs/FIGURE_CATALOG.md`, `docs/MODEL_CARD.md`, `docs/MODEL_ARCHITECTURE.md`,
    `docs/MODEL_TRAINING.md`, `docs/PROJECT_METHODOLOGY.md`,
    `docs/DATA_PREPROCESSING.md`, `docs/DATA_DICTIONARY.md`,
    `docs/TF_TO_PYTORCH_CONVERSION.md`, `reports/RESEARCH_REPORT.md`,
    `reports/PAPER_DRAFT.md`, `reports/TARGET_98_SCORECARD.md`) and
    `reports/PROJECT_COMPLETION_REPORT.md` (stage 30) are left to those stages -
    put prose in files they do not write.

## 10. Where to report a problem

Open an issue from the templates in `.github/ISSUE_TEMPLATE/` (bug report, or
documentation/evidence defect); the templates ask for the stage label, the log
path and the artefact that settles the question.

* A documentation or methodology defect: append a `COR-NN` row to the Corrections
  queue in `docs/DECISION_LOG.md` (never edit existing rows).
* A protocol decision: append a `DEC-NNN` row to `docs/DECISION_LOG.md`.
* A bug in a stage: report it with the stage label and the log path
  `results/logs/stage<label>.log`.
* A security or secret-handling issue: see `SECURITY.md`.
