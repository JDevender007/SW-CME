"""Stage 51 — validation-only attempt on the 17 unreachable cells (DEC-082).

Frozen design, pre-registered before the first fit exists:

* cells: the 17 regression cells stage 33 proved cannot reach R^2 0.90 with the
  64-feature inputs (all except Vsw +1 h/+3 h and |B| +1 h)
* candidates (all fitted on train as residual models, compared on validation
  only, identical validation rows): frozen selected form refitted; tuned
  LightGBM; tuned XGBoost; histogram gradient boosting; tuned LightGBM plus
  72/168/648 h long lags; mean ensemble of the three tuned boosters
* promising = validation MAE at least 2 % below the residual baseline; a flag
  is a measurement, not adoption
* the test split is never read: no test metrics are computed or written, and
  the 20 committed cells are unchanged whatever the tally says

Stage 33's saturation evidence predicts few or no promising cells. The long
lags are the one genuinely new information source in the probe.

Outputs: ``results/exp_38_unreachable_attempt/{summary.json,cells.csv}``.
"""
from __future__ import annotations

import argparse
import json
import math
import numbers
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import eval as E  # noqa: E402
from vssc_sw.v2.dataset import load_omni  # noqa: E402
from vssc_sw.v2.models import make_model  # noqa: E402
from vssc_sw.v2.unreachable_probe import (  # noqa: E402
    PROMISING_PCT,
    add_longlags,
    ensemble_mean,
    longlag_columns,
    make_hgb,
    make_tuned_lightgbm,
    make_tuned_xgboost,
)


def _strict_json(obj):
    """Normalise a result tree to strict RFC-8259 JSON (non-finite -> null)."""
    if isinstance(obj, dict):
        return {str(k): _strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strict_json(v) for v in obj]
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, numbers.Integral):
        return int(obj)
    if isinstance(obj, numbers.Real):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


def _family(selected: str) -> str:
    return selected[: -len("_res")] if selected.endswith("_res") else selected


def _prep(df: pd.DataFrame, feat_cols: list[str], long_cols: list[str],
          target: str, param: str):
    """Usable rows for one split: features, long-lag features, level and base."""
    ok = df[target].notna() & df[param].notna()
    sub = df.loc[ok]
    X = sub[feat_cols].reset_index(drop=True)
    Xl = sub[feat_cols + long_cols].reset_index(drop=True)
    y = sub[target].to_numpy(dtype=float)
    base = sub[param].to_numpy(dtype=float)
    return X, Xl, y, base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help="smoke run: restrict to these cell keys (never used for results)")
    args = ap.parse_args()

    P = paths()
    exp = P["results"] / "exp_38_unreachable_attempt"
    exp.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 51 — unreachable-cells attempt, validation only (DEC-082)", flush=True)
    print("=" * 70, flush=True)

    manifest = json.loads((P["processed"] / "v2" / "manifest_core.json")
                          .read_text(encoding="utf-8"))
    feat_cols = manifest["feature_cols"]
    long_cols = longlag_columns()

    ceiling = json.loads((P["results"] / "exp_20_ceiling" / "ceiling.json")
                         .read_text(encoding="utf-8"))
    reachable = set(ceiling["reachable_tasks"])
    selected = pd.read_csv(P["results"] / "exp_03_trees" / "selected_models.csv")
    tree_tab = pd.read_csv(P["results"] / "exp_03_trees" / "tree_models.csv")

    omni = load_omni()
    t0 = time.time()
    splits: dict[str, pd.DataFrame] = {}
    for s in ("train", "val", "test"):
        df = pd.read_parquet(P["processed"] / "v2" / f"ds_core_{s}.parquet")
        splits[s], _ = add_longlags(df, omni)
    print(f"[51] splits loaded with {len(long_cols)} long-lag columns "
          f"({time.time() - t0:.0f}s); test split is never read below", flush=True)

    out: dict = {"stage": 51, "decision": "DEC-082",
                 "design": {
                     "question": ("can tuned boosters, an ensemble, or 72/168/648 h "
                                  "recurrence lags move the 17 unreachable cells?"),
                     "evaluation": "validation only - the test split is not read",
                     "candidates": ["baseline_residual", "tuned_lightgbm", "tuned_xgboost",
                                    "hgb", "tuned_lightgbm_longlags", "ensemble_mean"],
                     "promising_rule": (f"validation MAE at least {PROMISING_PCT:g} % below "
                                        "the residual baseline on identical rows"),
                     "selection": ("none - flags are measurements; committed cells unchanged "
                                   "(DEC-082)")},
                 "promising_pct": PROMISING_PCT,
                 "cells": {}}

    csv_rows = []
    for _, srow in selected.iterrows():
        param, hz = str(srow["param"]), int(srow["horizon_h"])
        key = f"{param}_{hz}h"
        if key in reachable:
            continue
        if args.only and key not in args.only:
            continue
        target = f"target_{param}_{hz}h"
        sel_model = str(srow["selected_model"])
        fam = _family(sel_model)
        trow = tree_tab[(tree_tab.model == sel_model) & (tree_tab.param == param)
                        & (tree_tab.horizon_h == hz)]
        committed_val_mae = float(trow.iloc[0].val_MAE) if len(trow) else None

        Xtr, Xltr, ytr, btr = _prep(splits["train"], feat_cols, long_cols, target, param)
        Xva, Xlva, yva, bva = _prep(splits["val"], feat_cols, long_cols, target, param)
        resid_tr = ytr - btr

        factories = {
            "baseline_residual": (partial(make_model, fam), Xtr, Xva),
            "tuned_lightgbm": (make_tuned_lightgbm, Xtr, Xva),
            "tuned_xgboost": (make_tuned_xgboost, Xtr, Xva),
            "hgb": (make_hgb, Xtr, Xva),
            "tuned_lightgbm_longlags": (make_tuned_lightgbm, Xltr, Xlva),
        }
        cands: dict[str, dict] = {}
        level_preds: dict[str, np.ndarray] = {}
        for name, (factory, X_tr, X_va) in factories.items():
            model = factory()
            model.fit(X_tr, resid_tr)
            pred = bva + np.asarray(model.predict(X_va), dtype=float)
            level_preds[name] = pred
            cands[name] = {"val": E.metrics(yva, pred)}
        ens = ensemble_mean([level_preds["tuned_lightgbm"], level_preds["tuned_xgboost"],
                             level_preds["hgb"]])
        cands["ensemble_mean"] = {"val": E.metrics(yva, ens)}

        base_mae = cands["baseline_residual"]["val"]["MAE"]
        for name, rec in cands.items():
            mae = rec["val"]["MAE"]
            rec["improvement_pct"] = float(100.0 * (base_mae - mae) / base_mae) if base_mae else None
            rec["promising"] = bool(name != "baseline_residual"
                                    and rec["improvement_pct"] is not None
                                    and rec["improvement_pct"] >= PROMISING_PCT)
            csv_rows.append({
                "cell": key, "param": param, "horizon_h": hz,
                "selected_committed": sel_model, "candidate": name,
                "val_mae": mae, "val_r2": rec["val"].get("R2"),
                "improvement_pct_vs_baseline": rec["improvement_pct"],
                "promising": rec["promising"],
            })

        best_name = max((n for n in cands if n != "baseline_residual"),
                        key=lambda n: cands[n]["improvement_pct"])
        out["cells"][key] = {
            "param": param, "horizon_h": hz,
            "selected_committed": sel_model,
            "committed_val_mae": committed_val_mae,
            "n_val": int(len(yva)),
            "candidates": cands,
            "best_candidate": best_name,
            "best_improvement_pct": cands[best_name]["improvement_pct"],
            "promising": bool(cands[best_name]["promising"]),
        }
        b = cands[best_name]
        print(f"[51] {key:28s} committed={sel_model:18s} baseline valMAE={base_mae:.3f} "
              f"best={best_name} {b['val']['MAE']:.3f} "
              f"({b['improvement_pct']:+.2f}%, R2_val={b['val'].get('R2'):+.3f})", flush=True)

    tally = {
        "n_cells": len(out["cells"]),
        "n_promising_cells": int(sum(1 for c in out["cells"].values() if c["promising"])),
        "promising_by_candidate": {
            name: int(sum(1 for c in out["cells"].values()
                          if c["candidates"][name]["promising"]))
            for name in ("tuned_lightgbm", "tuned_xgboost", "hgb",
                         "tuned_lightgbm_longlags", "ensemble_mean")
        },
        "best_val_r2_by_cell": {k: c["candidates"][c["best_candidate"]]["val"].get("R2")
                                for k, c in out["cells"].items()},
    }
    out["tally"] = tally
    out["elapsed_s"] = round(time.time() - t0, 1)

    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_strict_json(out), f, indent=2, allow_nan=False)
    pd.DataFrame(csv_rows).to_csv(exp / "cells.csv", index=False)
    print(f"[51] {len(out['cells'])} cells, promising={tally['n_promising_cells']} "
          f"in {out['elapsed_s']:.0f}s -> {exp}", flush=True)
    print("STAGE 51 OK", flush=True)


if __name__ == "__main__":
    main()
