"""Stage 25 — forecast skill by geomagnetic activity regime (extreme-event analysis).

The v1 objective list asked for extreme-event performance and it was never reported.
This stage closes that gap for the Vsw tasks: the test rows are split by the *target*
speed using the same thresholds as `baselines.py` (quiet < 400, disturbed 400–600,
storm >= 600 km/s), and each selected model is scored inside each regime against
persistence on the same rows.

The regime is defined on the target, not on the input, so it is an evaluation split
only — it never enters a model.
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
from vssc_sw.v2.dataset import build_all  # noqa: E402

REGIMES = (("quiet", None, 400.0), ("disturbed", 400.0, 600.0), ("storm", 600.0, None))


def classify(v: np.ndarray) -> np.ndarray:
    out = np.full(len(v), "unknown", dtype=object)
    ok = np.isfinite(v)
    out[ok & (v < 400)] = "quiet"
    out[ok & (v >= 400) & (v < 600)] = "disturbed"
    out[ok & (v >= 600)] = "storm"
    return out


def main():
    P = paths()
    exp = P["results"] / "exp_13_extreme_events"
    exp.mkdir(parents=True, exist_ok=True)
    pred = P["predictions"] / "v2"
    print("=" * 70, flush=True)
    print("STAGE 25 — skill by activity regime (extreme events)", flush=True)
    print("=" * 70, flush=True)

    sel = pd.read_csv(P["results"] / "exp_03_trees" / "selected_models.csv")
    sel = sel[sel["param"] == "flow_speed_kms"]
    ds = build_all(horizons=[1, 3, 6, 12, 24], save=False, verbose=False)
    test = ds["splits"]["test"].set_index("timestamp_utc")

    # Cross-check: stage 13 already scored persistence inside each regime. Reusing that
    # table ties this analysis to an independent artefact instead of leaving it orphaned.
    base_act = pd.read_csv(P["results"] / "exp_02_baselines" / "baselines_activity_vsw.csv")
    base_act = base_act[base_act["baseline"] == "persistence"].set_index(
        ["horizon_h", "activity"])["MAE"]

    rows = []
    for _, r in sel.iterrows():
        h, m = int(r["horizon_h"]), r["selected_model"]
        fp = pred / f"{m}_flow_speed_kms_{h}h_test.parquet"
        if not fp.exists():
            continue
        d = pd.read_parquet(fp)
        ts = pd.DatetimeIndex(d["timestamp"])
        y = d["y_true"].to_numpy(dtype=float)
        p = d["y_pred"].to_numpy(dtype=float)
        base = test["flow_speed_kms"].reindex(ts).to_numpy(dtype=float)
        cls = classify(y)

        for name, lo, hi in REGIMES:
            mask = cls == name
            if mask.sum() < 30:
                continue
            mae_m = E.mae(y[mask], p[mask])
            mae_p = E.mae(y[mask], base[mask])
            ref = float(base_act.get((h, name), np.nan))
            rows.append({
                "param": "flow_speed_kms", "horizon_h": h, "model": m, "regime": name,
                "n": int(mask.sum()), "frac": float(mask.mean()),
                "mae_model": mae_m, "mae_persistence": mae_p,
                "mae_persistence_stage13": ref,
                "persistence_diff": mae_p - ref if np.isfinite(ref) else np.nan,
                "rmse_model": E.rmse(y[mask], p[mask]),
                "r2_model": E.r2(y[mask], p[mask]),
                "bias_model": E.bias(y[mask], p[mask]),
                "skill_vs_persistence": (1 - mae_m / mae_p) if mae_p else float("nan"),
            })
        rows.append({
            "param": "flow_speed_kms", "horizon_h": h, "model": m, "regime": "all",
            "n": int(len(y)), "frac": 1.0,
            "mae_model": E.mae(y, p), "mae_persistence": E.mae(y, base),
            "rmse_model": E.rmse(y, p), "r2_model": E.r2(y, p),
            "bias_model": E.bias(y, p),
            "skill_vs_persistence": (1 - E.mae(y, p) / E.mae(y, base)),
        })
        sub = [x for x in rows if x["horizon_h"] == h and x["model"] == m]
        print(f"[regime] Vsw +{h:2d}h {m:15s} " + "  ".join(
            f"{x['regime']}: n={x['n']:,} MAE={x['mae_model']:.2f} "
            f"skill={x['skill_vs_persistence']:+.3f}" for x in sub), flush=True)

    tab = pd.DataFrame(rows)
    tab.to_csv(exp / "regime_skill.csv", index=False)

    storm = tab[tab["regime"] == "storm"]
    summary = {
        "n_storm_rows_total": int(storm["n"].sum()),
        "storm_skill_min": float(storm["skill_vs_persistence"].min()),
        "storm_skill_max": float(storm["skill_vs_persistence"].max()),
        "n_cells_positive_in_storm": int((storm["skill_vs_persistence"] > 0).sum()),
        "n_cells": int(len(storm)),
        "max_abs_persistence_diff_vs_stage13": float(tab["persistence_diff"].abs().max()),
        "regime_thresholds_kms": {"quiet": "<400", "disturbed": "400-600", "storm": ">=600"},
    }
    with open(exp / "regime_skill.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2), flush=True)
    print("STAGE 25 OK", flush=True)


if __name__ == "__main__":
    main()
