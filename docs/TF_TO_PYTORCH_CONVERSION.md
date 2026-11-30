# DEEP MODELS: STATUS IN v2

This file replaces the v1 TensorFlow→PyTorch conversion note. It records what happened to the deep models rather than describing a pipeline that no longer exists.

## What v1 claimed

A GRU (lookback 12/24/48 h for +1/+3/+6 h) and a TCN-lite (5 dilated Conv1D blocks) were part of the v1 design, with metrics written to `results/metrics/` before the feature CSVs they claimed to evaluate were created.

## What v2 does (DEC-040: implemented, stage 32 not finished)

The pre-registered deep stage is implemented (`src/vssc_sw/v2/deep.py`, `scripts/32_deep_models_v2.py`) but has not yet written `results/exp_19_deep/deep_summary.json`. **No deep number exists, so none is quoted anywhere**; until the stage finishes, the results v2 reports are those of the tree/linear system.

1. The v1 deep-model metrics stay invalidated (audit D-27): their files pre-date the inputs they describe, and DEC-040 forbids comparing them.
2. Everything a deep model needs is already fixed rather than improvised: a declared 24-hour lookback window with a matching embargo, the same chronological splits, paired bootstrap and three-seed protocol as the trees, and a decision entry written **before** any implementation code.


The three requirements under "What would be required to add one" are met by DEC-040 — this document quotes no deep result until stage 32 does.
