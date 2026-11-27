"""Model-choice sensitivity: is the validation-selected model decisive on test? (stage 29)

Why this exists
---------------
Selection is done on validation only (DEC-006), which is the correct protocol, but it
leaves one question unanswered that any reviewer will ask: **would a different candidate
have given a materially different headline?** Stage 14 reports the selected model's test
MAE and nothing about the runner-up, so the reader cannot tell a decisive choice from one
that was decided by noise.

This module answers that as a *diagnosis*, never as a re-selection:

* The 6 candidates of stage 14 (3 families x {level, residual} target) are re-ranked by
  their **validation** MAE, which is the rule that was actually used. The runner-up is the
  second-best on validation.
* Both are then scored on the **test** split on the *common* rows — residual models drop
  rows whose base value is finite, so the two models do not cover identical row sets, and
  comparing their headline MAEs directly would be an apples-to-oranges comparison.
* The statistic is paired ``dMAE = MAE(runner-up) - MAE(selected)`` with a moving-block
  bootstrap CI. Positive means the selected model was the better one on test.
* "Decisive" means the 95 % CI excludes zero. A task where the CI spans zero is reported
  as **selection not decisive**, i.e. the headline would have been statistically
  indistinguishable had the validation tie gone the other way.

Fairness of the ranking itself
------------------------------
Stage 14's own ``val_MAE``/``test_MAE`` columns are computed on each model's own row set,
which differs by a few hundred rows between a level and a residual model. Ranking six
candidates on numbers computed over different rows is not strictly comparable, so this
module recomputes every candidate's MAE on the **rows all six cover** and ranks on that.
The two rankings are both reported: if they ever disagree, the selection would have
changed under the fair comparison, and that is stated rather than hidden.

Nothing here changes any selected model, and no model is re-chosen on test. The output is
a caveat attached to the selection claim, not a new selection.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import eval as E


def load_candidates(tree_models: Path) -> pd.DataFrame:
    """The stage-14 candidate table, with the selected model flagged per task."""
    d = pd.read_csv(tree_models)
    need = {"model", "param", "horizon_h", "selected", "val_MAE", "test_MAE"}
    missing = need - set(d.columns)
    if missing:
        raise ValueError(f"tree_models.csv is missing columns: {sorted(missing)}")
    return d


def _read(pred_dir: Path, model: str, param: str, horizon: int, split: str) -> pd.DataFrame | None:
    p = pred_dir / f"{model}_{param}_{horizon}h_{split}.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    return d[["timestamp", "y_true", "y_pred"]].rename(columns={"y_pred": model})


def common_frame(pred_dir: Path, models, param: str, horizon: int,
                 split: str) -> pd.DataFrame | None:
    """Inner-join every candidate's predictions onto the rows all of them cover."""
    out = None
    for m in models:
        d = _read(pred_dir, m, param, horizon, split)
        if d is None:
            return None
        out = d if out is None else out.merge(d, on=["timestamp", "y_true"], how="inner")
    return out


def common_maes(pred_dir: Path, models, param: str, horizon: int, split: str) -> dict | None:
    """{model: MAE} for every candidate on the rows they all share, plus the row count."""
    f = common_frame(pred_dir, models, param, horizon, split)
    if f is None or len(f) == 0:
        return None
    y = f["y_true"].to_numpy(float)
    return {"n": int(len(f)),
            "mae": {m: float(np.mean(np.abs(y - f[m].to_numpy(float)))) for m in models}}


def rank_on(common: dict, models) -> dict:
    """{model: rank} with 1 = best, ties broken by model name for determinism."""
    order = sorted(models, key=lambda m: (common["mae"][m], m))
    return {m: i + 1 for i, m in enumerate(order)}


def _persistence_mae(pred_dir: Path, param: str, horizon: int, frame: pd.DataFrame):
    """MAE of the persistence baseline restricted to the rows in ``frame``.

    Taken from the released persistence prediction file rather than reconstructed, so the
    margin over persistence is measured on exactly the rows the two candidates share.
    """
    p = pred_dir / f"persistence_{param}_{horizon}h_test.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    d = d[["timestamp", "y_true", "y_pred"]].rename(columns={"y_pred": "persistence"})
    m = frame.merge(d, on=["timestamp", "y_true"], how="inner")
    if len(m) == 0:
        return None
    y = m["y_true"].to_numpy(float)
    return float(np.mean(np.abs(y - m["persistence"].to_numpy(float))))


def paired_delta(pred_dir: Path, selected: str, runner_up: str,
                 param: str, horizon: int) -> dict | None:
    """Paired dMAE of the runner-up minus the selected model on their common rows."""
    f = common_frame(pred_dir, [selected, runner_up], param, horizon, "test")
    if f is None or len(f) == 0:
        return None
    y = f["y_true"].to_numpy(float)
    ea = np.abs(y - f[selected].to_numpy(float))
    eb = np.abs(y - f[runner_up].to_numpy(float))
    delta = eb - ea
    lo, hi = E.block_bootstrap_ci_series(delta, np.mean)
    mae_p = _persistence_mae(pred_dir, param, horizon, f)
    margin = None if mae_p is None else mae_p - float(ea.mean())
    return {
        "n_common": int(len(f)),
        "mae_selected_paired": float(ea.mean()),
        "mae_runnerup_paired": float(eb.mean()),
        "mae_persistence_common": mae_p,
        "margin_over_persistence": margin,
        "delta_mae": float(delta.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "decisive": bool(np.isfinite(lo) and np.isfinite(hi)
                         and not (lo <= 0.0 <= hi)),
        "runner_up_beats_persistence": (None if mae_p is None
                                        else bool(eb.mean() < mae_p)),
        # the conclusion "the learned model beats persistence" would flip only if the
        # runner-up had been more than the whole margin worse than the selected model
        "selection_flips_beats_persistence": (None if margin is None
                                              else bool(float(delta.mean()) > margin)),
    }


def run(d: pd.DataFrame, pred_dir: Path) -> tuple[pd.DataFrame, dict]:
    """One row per task: validation ranking, paired test comparison, verdict."""
    d = d.copy()
    d["val_rank_own"] = (d.sort_values(["param", "horizon_h", "val_MAE"])
                          .groupby(["param", "horizon_h"]).cumcount() + 1)
    rows = []
    for (param, hz), g in d.groupby(["param", "horizon_h"], sort=True):
        models = list(g["model"])
        if len(models) < 2:
            raise AssertionError(f"{param}+{int(hz)}h has {len(models)} candidates")
        sel = g[g["selected"]]
        if len(sel) != 1:
            raise AssertionError(f"{param}+{int(hz)}h has {len(sel)} selected models")
        sel = sel.iloc[0]

        v_common = common_maes(pred_dir, models, param, int(hz), "val")
        t_common = common_maes(pred_dir, models, param, int(hz), "test")
        if v_common is None or t_common is None:
            raise FileNotFoundError(f"missing candidate predictions for {param}+{int(hz)}h")
        v_rank = rank_on(v_common, models)
        t_rank = rank_on(t_common, models)

        # the runner-up is the strongest candidate *other than* the selected one, so the
        # comparison stays well-defined even when the fair-row ranking puts the selected
        # model second (which is precisely the case this stage exists to detect)
        others = [m for m in models if m != sel["model"]]
        runner_up = min(others, key=lambda m: (v_rank[m], m))
        if runner_up == sel["model"]:
            raise AssertionError(f"{param}+{int(hz)}h: runner-up equals the selected model")
        pd_ = paired_delta(pred_dir, sel["model"], runner_up, param, int(hz))
        if pd_ is None:
            raise FileNotFoundError(f"no paired predictions for {param}+{int(hz)}h")

        rec = {
            "param": param, "horizon_h": int(hz), "n_candidates": len(models),
            "selected_model": sel["model"],
            "selected_val_rank_own": int(sel["val_rank_own"]),
            "selected_val_rank_common": int(v_rank[sel["model"]]),
            "selected_test_rank_common": int(t_rank[sel["model"]]),
            "val_ranking_changed_by_fair_rows": bool(
                v_rank[sel["model"]] != sel["val_rank_own"]),
            "fair_val_winner": min(models, key=lambda m: (v_rank[m], m)),
            "selected_is_fair_val_best": bool(v_rank[sel["model"]] == 1),
            "selected_is_test_best_common": bool(t_rank[sel["model"]] == 1),
            "test_best_model": min(models, key=lambda m: (t_rank[m], m)),
            "runner_up_model": runner_up,
            "runner_up_val_rank_common": int(v_rank[runner_up]),
            "runner_up_test_rank_common": int(t_rank[runner_up]),
            "n_common_all_val": v_common["n"],
            "n_common_all_test": t_common["n"],
            "mae_selected_own": float(sel["test_MAE"]),
            "mae_runnerup_own": float(g.loc[g["model"] == runner_up, "test_MAE"].iloc[0]),
            "mae_selected_common": pd_["mae_selected_paired"],
            "mae_runnerup_common": pd_["mae_runnerup_paired"],
            "n_common_pair": pd_["n_common"],
            "mae_persistence_common": pd_["mae_persistence_common"],
            "margin_over_persistence": pd_["margin_over_persistence"],
            "selection_effect_pct_of_persistence": (
                None if pd_["mae_persistence_common"] is None
                else 100.0 * abs(pd_["delta_mae"]) / pd_["mae_persistence_common"]),
            "selection_effect_vs_margin": (
                None if not pd_["margin_over_persistence"]
                else abs(pd_["delta_mae"]) / pd_["margin_over_persistence"]),
            "runner_up_beats_persistence": pd_["runner_up_beats_persistence"],
            "selection_flips_beats_persistence":
                pd_["selection_flips_beats_persistence"],
            "delta_mae": pd_["delta_mae"],
            "ci_low": pd_["ci_low"], "ci_high": pd_["ci_high"],
            "decisive": pd_["decisive"],
        }
        rows.append(rec)
    tab = pd.DataFrame(rows)

    dm = tab["delta_mae"]
    has = dm.notna()
    decisive = tab[tab["decisive"] == True]  # noqa: E712
    summary = {
        "n_tasks": int(len(tab)),
        "n_decisive": int(len(decisive)),
        "n_not_decisive": int(len(tab) - len(decisive)),
        "n_selected_is_test_best_common": int(tab["selected_is_test_best_common"].sum()),
        "n_val_ranking_changed_by_fair_rows": int(
            tab["val_ranking_changed_by_fair_rows"].sum()),
        "n_selected_beats_runner_up_on_test": int((dm > 0).sum()),
        "n_paired": int(has.sum()),
        "n_runner_up_beats_persistence": int(
            tab["runner_up_beats_persistence"].fillna(False).astype(bool).sum()),
        "n_selection_flips_beats_persistence": int(
            tab["selection_flips_beats_persistence"].fillna(False).astype(bool).sum()),
        "max_selection_effect_vs_margin": (
            float(tab["selection_effect_vs_margin"].max())
            if tab["selection_effect_vs_margin"].notna().any() else None),
        "max_selection_effect_pct_of_persistence": (
            float(tab["selection_effect_pct_of_persistence"].max())
            if tab["selection_effect_pct_of_persistence"].notna().any() else None),
        "mean_abs_delta_mae": float(dm.abs().mean()) if has.any() else None,
        "median_abs_delta_mae": float(dm.abs().median()) if has.any() else None,
        "max_cost_of_selection": float(dm.min()) if has.any() else None,
        "max_benefit_of_selection": float(dm.max()) if has.any() else None,
        "worst_task": (tab.loc[dm[has].idxmin(), ["param", "horizon_h"]].to_dict()
                       if has.any() else None),
        "protocol": ("selected on validation MAE only (DEC-006); this table diagnoses how "
                     "decisive that choice was on test and never re-selects anything"),
        "pairing": "all candidate MAEs and the dMAE are computed on the rows the compared "
                   "models share, because residual-target models drop rows without a "
                   "finite base",
        "verdict_rule": "decisive = 95% moving-block bootstrap CI of dMAE excludes zero",
        "n_boot": 400, "block_hours": 24,
    }
    return tab, summary


def save(tab: pd.DataFrame, summary: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out_dir / "selection_sensitivity.csv", index=False)
    with open(out_dir / "selection_sensitivity.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
