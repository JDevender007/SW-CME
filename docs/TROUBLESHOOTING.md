# TROUBLESHOOTING

## `ModuleNotFoundError: vssc_sw`
Every script inserts `../src` at the top. Run scripts from the project root:
`python scripts/12_build_dataset_v2.py`, not from inside `scripts/`.

## `KeyError: 'target_...'`
The v2 dataset must be built before training. Run stage 12 first, or use
`python scripts/run_all_v2.py`.

## Out-of-memory while training
RAM is 15.3 GB on the reference machine. Stages 14 and 18 hold four full hourly
splits at once. Close other GPU/CPU jobs; reduce `n_estimators` in
`src/vssc_sw/v2/models.py` if needed, and record the change in the decision log.

## SVR is much slower than the trees
RBF SVR is O(n²). The pipeline subsamples 6,000 training rows and scales the target
(DEC-015); both are documented in the model table. Do not raise the subsample above
~30,000 on this machine.

## Figures are missing
`scripts/20_figures_v2.py` skips any figure whose source artefact is absent and prints
`[figure] FAILED ...`. Re-run the producing stage first. Check
`results/exp_09_figures/figure_index.json`.

## Stage 21 fails with `FileNotFoundError`
It reads every `results/exp_XX/` artefact. Run stages 12–26 first, or run the stages
you need and accept that the reports will be incomplete (each missing block is printed
as "_stage NN has not been run_" rather than invented).

## Stage 27 reports a drifted claim
`scripts/27_verify_claims.py` rebuilds `docs/CLAIM_LEDGER.md` Part D from `results/` and
diffs it against the committed file. A `DRIFT C-1xx` line means a model or prediction was
re-run after the ledger was last written: re-run `scripts/21_reports_v2.py`, then stage 27.
Never edit Part D by hand — it is generated, and the verifier will flag the edit.

## `compare_results.py` reports DRIFT
Two different problems look the same here, so read the field names it prints:

* `train_seconds`, `generated_utc`, ... listed under *ignored* - not drift. Those cells
  are run-time metadata and are never counted (DEC-044).
* a real field (a metric, a count, a skill score) - the tree no longer matches the
  revision you compared to. If you did not touch the code, the committed artefact was
  probably written by an older revision: re-run that stage and commit its output, which
  is what COR-11 found. If you did touch the code, the change altered a number - say so
  in the claim ledger rather than re-running until it agrees.

A `NaN -> number` difference means an artefact was written before a bug fix (that is
exactly COR-11) or that a value became defined where it was previously undefined.

## Windows `python -c "..."` with quotes fails
Multi-line `python -c` breaks in this shell. Write a temporary `.py` file and run it.

## UnicodeEncodeError in logs
The console encoding is not UTF-8. The pipeline writes JSON/CSV as UTF-8 and only
prints ASCII to stdout; if you add non-ASCII prints, redirect the log to a file.

## `aiapy` / `statsmodels` missing
`aiapy` is only needed to reprocess raw AIA FITS for degradation correction; the
v2 Tier-1 results use pre-extracted daily statistics. Install with
`python -m pip install --user aiapy` into the shared environment if you need it.

## Test metrics look worse than the legacy pipeline
The legacy numbers were computed on rows where every engineered feature was non-null
(47,747 test rows). The v2 dataset keeps rows with missing driver values and lets the
model handle them (52,848 test rows). The two are not comparable; compare v2 numbers
only against v2 baselines.
