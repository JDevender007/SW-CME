QUARANTINED OUTPUTS - STAGE 32 RUN OF 2026-11-30 (see COR-08, docs/DECISION_LOG.md)

These files are NOT results. They were produced by the first stage-32 run,
which had a scoring bug:

  * the networks are trained against the z-scored target (train mean/std), so
    predict() returns a STANDARDIZED value;
  * train_one()'s early-stopping MAE and stage 32's ensure_fit() metrics both
    compared that standardized output with the UNSCALED target.

Effect: every reported MAE equalled mean|y| regardless of architecture, epoch
or seed (Vsw ~421.0, Np ~6.35, |B| ~4.8-5.0, Bz ~1.33), the early-stopping
criterion was meaningless, and architecture selection was therefore arbitrary.

Fix (same day, before any figure, report or ledger row consumed this run):
  * deep.invert_target(p, mean, std) inverts the train scaler and is applied
    in both places (src/vssc_sw/v2/deep.py, scripts/32_deep_models_v2.py);
  * the scaler is persisted in each fit JSON (target_mean / target_std) and
    ensure_fit refuses to reuse a fit record without it;
  * a regression test asserts the scored MAE is in target units.

No ledger row, figure, report or commit ever quoted these numbers; the stage
was killed mid-run and the outputs moved here instead of deleted, so the
failed run stays auditable. The re-run writes fresh files at the canonical
paths (results/exp_19_deep/fits/, results/predictions/v2/deep/,
models/v2/deep/).
