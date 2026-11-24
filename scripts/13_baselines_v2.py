"""Stage 13 — required baselines: persistence, 27-day recurrence, climatology, Ridge, SVR."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import eval as E  # noqa: E402
from vssc_sw.v2.baselines import run_baselines  # noqa: E402
from vssc_sw.v2.dataset import HORIZONS_T1, PARAMS, build_all  # noqa: E402
from vssc_sw.v2.models import run_one  # noqa: E402


def main():
    P = paths()
    exp = P["results"] / "exp_02_baselines"
    pred = P["predictions"] / "v2"
    mdl = P["models"] / "v2" / "linear"
    for d in (exp, pred, mdl):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 13 — baselines (persistence / recurrence / climatology / Ridge / SVR)", flush=True)
    print("=" * 70, flush=True)

    ds = build_all(horizons=HORIZONS_T1, save=False, verbose=False)
    splits, cols = ds["splits"], ds["feature_cols"]

    bl = run_baselines(splits, HORIZONS_T1, exp, pred_dir=pred)

    rows, allres = [], {}
    for name in ("ridge", "svr"):
        for p in PARAMS:
            for h in HORIZONS_T1:
                r = run_one(name, p, h, splits, cols, exp / "per_model", pred, mdl,
                            svr_max_train=6000)
                allres[f"{name}_{p}_{h}h"] = r
                row = {"model": name, "param": p, "horizon_h": h}
                for s in ("val", "test"):
                    for k in ("n", "MAE", "RMSE", "R2", "Bias", "MAPE"):
                        row[f"{s}_{k}"] = r["splits"][s].get(k)
                rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(exp / "linear_models.csv", index=False)

    # skill versus persistence on the test split
    pref = bl["persistence_ref"].set_index(["param", "horizon_h"])["persistence_MAE"]
    tab["skill_vs_persistence"] = [
        1.0 - r["test_MAE"] / pref.loc[(r["param"], r["horizon_h"])] for _, r in tab.iterrows()
    ]
    tab.to_csv(exp / "linear_models.csv", index=False)

    print("\nTest MAE by model / parameter / horizon", flush=True)
    piv = tab.pivot_table(index=["param", "horizon_h"], columns="model", values="test_MAE")
    print(piv.round(3).to_string(), flush=True)

    summary = {
        "baselines": {k: {s: bl["results"][k][s] for s in ("train", "val", "test")}
                      for k in bl["results"]},
        "linear": {k: v["splits"] for k, v in allres.items()},
        "best_nonlearned": {},
    }
    # best non-learned baseline per task (selected on validation)
    for p in PARAMS:
        for h in HORIZONS_T1:
            cands = {b: bl["results"][f"{b}_{p}_{h}h"]["val"]["MAE"]
                     for b in ("persistence", "recurrence27d", "climatology")}
            best = min(cands, key=cands.get)
            summary["best_nonlearned"][f"{p}_{h}h"] = {
                "baseline": best, "val_MAE": cands[best],
                "test_MAE": bl["results"][f"{best}_{p}_{h}h"]["test"]["MAE"]}
    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)

    print("\nBest non-learned baseline per task (validation-selected)", flush=True)
    for k, v in summary["best_nonlearned"].items():
        print(f"  {k:28s} {v['baseline']:14s} val {v['val_MAE']:9.3f}  test {v['test_MAE']:9.3f}",
              flush=True)
    print("STAGE 13 OK", flush=True)


if __name__ == "__main__":
    main()
