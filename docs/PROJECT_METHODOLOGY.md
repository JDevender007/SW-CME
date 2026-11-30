# METHODOLOGY (v2)

## 1. Data

| Source | Role |
|---|---|
| OMNI hourly, 2010-01-01 → 2026-01-10 | drivers and targets |
| CDAW CME catalogue, 42,342 events | occurrence labels, CME parameters, in-transit features |
| Richardson–Cane ICME matches, 623 events | transit-time labels |
| SDO/AIA daily 193 Å and 211 Å | +24…+96 h imagery arm |

NASA DONKI CME catalogue acquired under DEC-039 (9,003 records) and cross-checked against CDAW under DEC-041 (8,129 matched pairs within ±6 h, Jaccard 0.324; see `results/exp_18_cdaw_donki/`)

## 2. Features (strictly causal)

For a row at time `t` the model may see only: instantaneous L1 state at `t`, lags `t−k` for `k ≥ 1 h`, trailing windows ending at `t−1 h`, and calendar fields.

Geomagnetic indices (Kp, Dst, Ap, Ae) are **excluded** from the default feature set because they are responses to the solar wind, not drivers (DEC-005). They appear only in the ablation of stage 19.

## 3. Targets and splits

`y(t+h)` for h ∈ {1,3,6,12,24} h on four parameters, plus the residual form `y(t+h) − y(t)`. Splits are chronological with a `max(horizon)` embargo purge.

## 4. Models and selection

Five regression families, two target forms, 120 fits; selection on validation MAE only; test scored once. See `docs/MODEL_ARCHITECTURE.md`.

## 5. Evaluation

| Question | Metric |
|---|---|
| How accurate is the point forecast? | MAE, RMSE, R², bias, MAPE |
| Is it better than doing nothing? | skill vs persistence, and vs the best non-learned baseline |
| Is the improvement real? | paired moving-block bootstrap, 24 h blocks, 95 % CI |
| Is it stable? | three seeds |
| Is the probability honest? | PR-AUC against base rate, Brier, ECE, reliability |
| Is the interval honest? | empirical coverage against nominal, plus rolling recalibration |

No single aggregate score is reported. Each task stands alone, because an average would hide the tasks where skill is zero or negative.

## 6. Governance

* `docs/CLAIM_LEDGER.md` — one row per quotable claim.
* `docs/DECISION_LOG.md` — append-only protocol decisions.
* `configs/splits.yaml` — the split contract.
* `reports/project_audit/FILE_MOVEMENT_LOG.csv` — every move, copy and delete.

## 7. What the method cannot do

* It cannot forecast CME launch from L1 state; the task is causally ill-posed (DEC-022).
* It cannot measure CME speed or width without a coronagraph (DEC-017).
* It cannot guarantee interval coverage across a solar-cycle boundary (DEC-024).
