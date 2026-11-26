# DEEP MODELS: STATUS IN v2

This file replaces the v1 TensorFlow→PyTorch conversion note. It records what happened to the deep models rather than describing a pipeline that no longer exists.

## What v1 claimed

A GRU (lookback 12/24/48 h for +1/+3/+6 h) and a TCN-lite (5 dilated Conv1D blocks) were part of the v1 design, with metrics written to `results/metrics/` before the feature CSVs they claimed to evaluate were created.

## What v2 does

**No deep model is trained or reported.** Reasons, in order of weight:

1. The v1 deep-model metrics are among the invalidated artefacts (audit D-27): their files pre-date the inputs they describe, so they cannot be reproduced or trusted.
2. The v2 feature contract is a flat 64-column row. A sequence model needs an explicit lookback tensor and its own leakage analysis; adding that without a validation comparison would create an unvalidated claim.
3. The tree models already reach the persistence-dominated ceiling at +1 h (R² 0.9825) and the remaining error at longer horizons is not a capacity problem — it is missing upstream information (see `reports/TARGET_98_SCORECARD.md`).

## What would be required to add one

* A declared lookback window and a matching embargo (the purge must cover `lookback + horizon`).
* Training on the same chronological splits, with the same paired bootstrap and three-seed protocol as the trees.
* A ledger row and a decision entry before any number is quoted.

Until those exist, the honest statement is: v2 is a tree/linear system, and that is what the results describe.
