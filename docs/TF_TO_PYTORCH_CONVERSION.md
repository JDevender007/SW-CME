# DEEP MODELS: STATUS IN v2

This file replaces the v1 TensorFlow→PyTorch conversion note. It records what happened to the deep models rather than describing a pipeline that no longer exists.

## What v1 claimed

A GRU (lookback 12/24/48 h for +1/+3/+6 h) and a TCN-lite (5 dilated Conv1D blocks) were part of the v1 design, with metrics written to `results/metrics/` before the feature CSVs they claimed to evaluate were created.

## What v2 now does (DEC-040, stage 32)

A deep stage is trained and reported under the pre-registered DEC-040 protocol: lookback 24 hourly steps, GRU/LSTM/TCN/TRANSFORMER/CNN-LSTM, the same chronological splits, the same paired moving-block bootstrap and the same three-seed rule as the trees. 3 of 20 tasks pass the all-seed gate against the stage-14 selected trees, and 0 of 5 Vsw horizons pass it for the multimodal (base + cycle-removed AIA) ablation. Results: `results/exp_19_deep/deep_summary.json`; ledger rows are rendered from that artefact.

The three requirements below were met **before** any weight was trained, which is why DEC-040 exists in `docs/DECISION_LOG.md` ahead of the implementation code.


The v1 deep metrics stay invalidated (audit D-27) and are never compared against the DEC-040 results.