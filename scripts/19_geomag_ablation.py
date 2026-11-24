"""Stage 19 — geomagnetic ablation (explicitly NOT part of the default feature set, DEC-005).

Kp/Dst/Ap/Ae are *response* indices: they measure the magnetosphere's reaction to the
solar wind, so using them as forecast inputs is circular unless the operational lag is
stated. This experiment quantifies how much apparent skill they add, so the number can
be cited as a cautionary upper bound rather than as a result.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import eval as E  # noqa: E402
from vssc_sw.v2.dataset import GEOMAGNETIC_INDICES, build_all  # noqa: E402
from vssc_sw.v2.models import make_model  # noqa: E402

HORIZONS = (1, 6, 24)
PARAMS = ("flow_speed_kms", "bz_gsm_nt")


def fit_eval(cols, splits, param, h):
    target = f"target_{param}_{h}h"
    tr = splits["train"].dropna(subset=[target])
    va = splits["val"].dropna(subset=[target])
    te = splits["test"].dropna(subset=[target])
    m = make_model("lightgbm").fit(tr[cols], tr[target])
    return {
        "val": E.metrics(va[target], m.predict(va[cols])),
        "test": E.metrics(te[target], m.predict(te[cols])),
        "n_test": int(len(te)),
    }


def main():
    P = paths()
    exp = P["results"] / "exp_08_geomag_ablation"
    exp.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print("STAGE 19 — geomagnetic ablation (response indices)", flush=True)
    print("=" * 70, flush=True)

    core = build_all(horizons=list(HORIZONS), include_geomagnetic=False, save=False, verbose=False)
    geo = build_all(horizons=list(HORIZONS), include_geomagnetic=True, save=False, verbose=False)

    rows, out = [], {}
    for p in PARAMS:
        for h in HORIZONS:
            a = fit_eval(core["feature_cols"], core["splits"], p, h)
            b = fit_eval(geo["feature_cols"], geo["splits"], p, h)
            delta = 1.0 - b["test"]["MAE"] / a["test"]["MAE"]
            out[f"{p}_{h}h"] = {"core": a, "with_geomagnetic": b,
                                "relative_mae_change": delta}
            rows.append({"param": p, "horizon_h": h,
                         "core_MAE": a["test"]["MAE"], "geomag_MAE": b["test"]["MAE"],
                         "relative_change": delta,
                         "core_R2": a["test"]["R2"], "geomag_R2": b["test"]["R2"]})
            print(f"[ablation] {p:16s} +{h:2d}h  core {a['test']['MAE']:9.3f}  "
                  f"geomag {b['test']['MAE']:9.3f}  change {delta:+.2%}", flush=True)

    pd.DataFrame(rows).to_csv(exp / "geomag_ablation.csv", index=False)
    summary = {
        "excluded_by_default": list(GEOMAGNETIC_INDICES),
        "note": ("Response indices, not drivers. Any apparent gain is an upper bound and "
                 "is not reported as forecast skill. Availability lag not modelled here."),
        "results": out,
    }
    with open(exp / "geomag_ablation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print("STAGE 19 OK", flush=True)


if __name__ == "__main__":
    main()
