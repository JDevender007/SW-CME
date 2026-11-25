"""Stage 14 — gradient-boosted and random-forest models per (parameter, horizon).

Selection is by validation MAE only (DEC-006). Test metrics are reported once per
finalised model and are never used to choose anything.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import eval as E  # noqa: E402
from vssc_sw.v2.dataset import HORIZONS_T1, PARAMS, build_all  # noqa: E402
from vssc_sw.v2.models import run_one  # noqa: E402

MODELS = ("lightgbm", "xgboost", "random_forest",
          "lightgbm_res", "xgboost_res", "random_forest_res")


def family_of(name: str) -> tuple[str, bool]:
    """Map a candidate label to (model factory, residual-target flag)."""
    if name.endswith("_res"):
        return name[: -len("_res")], True
    return name, False


def main():
    P = paths()
    exp = P["results"] / "exp_03_trees"
    pred = P["predictions"] / "v2"
    mdl = P["models"] / "v2" / "trees"
    for d in (exp, pred, mdl):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 14 — tree models, 4 parameters x horizons 1/3/6/12/24 h", flush=True)
    print("=" * 70, flush=True)

    ds = build_all(horizons=HORIZONS_T1, save=False, verbose=False)
    splits, cols = ds["splits"], ds["feature_cols"]

    results = {}
    for m in MODELS:
        fam, is_res = family_of(m)
        for p in PARAMS:
            for h in HORIZONS_T1:
                r = run_one(m, p, h, splits, cols, exp / "per_model", pred, mdl,
                            residual=is_res, family=fam)
                results[f"{m}_{p}_{h}h"] = r

    # validation-based selection
    selected = {}
    for p in PARAMS:
        for h in HORIZONS_T1:
            cands = {m: results[f"{m}_{p}_{h}h"]["splits"]["val"]["MAE"] for m in MODELS}
            selected[(p, h)] = min(cands, key=cands.get)

    rows = []
    for key, r in results.items():
        row = {"model": r["model"], "param": r["param"], "horizon_h": r["horizon_h"],
               "n_features": r["n_features"], "train_seconds": r["train_seconds"],
               "selected": selected[(r["param"], r["horizon_h"])] == r["model"]}
        for s in ("val", "test"):
            for k in ("n", "MAE", "RMSE", "R2", "Bias", "MAPE"):
                row[f"{s}_{k}"] = r["splits"][s].get(k)
        rows.append(row)
    tab = pd.DataFrame(rows)

    # skill vs persistence, per task
    pref = pd.read_csv(P["results"] / "exp_02_baselines" / "persistence_reference.csv")
    lookup = {(r["param"], r["horizon_h"]): r["persistence_MAE"] for _, r in pref.iterrows()}
    tab["skill_vs_persistence"] = [
        1.0 - r["test_MAE"] / lookup[(r["param"], r["horizon_h"])] for _, r in tab.iterrows()
    ]
    # skill vs best non-learned baseline of the same task
    with open(P["results"] / "exp_02_baselines" / "summary.json") as f:
        bl = json.load(f)
    tab["skill_vs_best_nonlearned"] = [
        1.0 - r["test_MAE"] / bl["best_nonlearned"][f"{r['param']}_{r['horizon_h']}h"]["test_MAE"]
        for _, r in tab.iterrows()
    ]
    tab.to_csv(exp / "tree_models.csv", index=False)

    # selected-model table with bootstrap CI on test MAE
    sel_rows = []
    for (p, h), m in selected.items():
        pk = pred / f"{m}_{p}_{h}h_test.parquet"
        df = pd.read_parquet(pk)
        lo, hi = E.block_bootstrap_ci(df["y_true"], df["y_pred"], block=24, n_boot=400)
        sel_rows.append({
            "param": p, "horizon_h": h, "selected_model": m,
            "test_MAE": float((df["y_true"] - df["y_pred"]).abs().mean()),
            "ci95_low": lo, "ci95_high": hi,
            "n_test": int(len(df)),
            "skill_vs_persistence": 1.0 - float((df["y_true"] - df["y_pred"]).abs().mean())
                                     / lookup[(p, h)],
        })
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(exp / "selected_models.csv", index=False)

    summary = {
        "models": list(MODELS),
        "horizons_h": list(HORIZONS_T1),
        "params": list(PARAMS),
        "n_fits": len(results),
        "selected": {f"{p}_{h}h": m for (p, h), m in selected.items()},
        "selected_test": {f"{p}_{h}h": {
            "model": m,
            "MAE": results[f"{m}_{p}_{h}h"]["splits"]["test"]["MAE"],
            "R2": results[f"{m}_{p}_{h}h"]["splits"]["test"]["R2"],
            "MAPE": results[f"{m}_{p}_{h}h"]["splits"]["test"]["MAPE"],
            "skill_vs_persistence": float(
                1.0 - results[f"{m}_{p}_{h}h"]["splits"]["test"]["MAE"] / lookup[(p, h)]),
        } for (p, h), m in selected.items()},
    }
    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)

    print("\nSelected models (validation-selected) — test metrics", flush=True)
    print(sel.to_string(index=False), flush=True)
    print("STAGE 14 OK", flush=True)


if __name__ == "__main__":
    main()
