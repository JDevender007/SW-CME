"""Feature-family ablation for the Vsw regression tasks (stage 28).

Why this exists
---------------
The pipeline reports *that* the models beat persistence, and a descriptive gain ranking
(stage 17), but never *which block of causal features* carries the skill. The descriptive
ranking cannot answer that: correlated features split their gain arbitrarily. The
attribution question is answered by removing one family and re-fitting everything else.

Design (fixed before the test split was scored, DEC-035)
-------------------------------------------------------
* Task set: Vsw at +1/+3/+6/+12/+24 h. One learner (LightGBM, residual target) is used for
  every arm so the feature effect is not confounded with the model family. This is *not*
  the selected model at +24 h (that is a random forest); the ablation is therefore
  "relative to a fixed learner", and says nothing about the selected model's internals.
* Arms: the full set and four leave-one-family-out sets
  (`instantaneous`, `lag`, `rolling`, `calendar`).
* Statistic: dMAE = MAE(without family) - MAE(all), paired on the same test rows.
  Positive dMAE means the family carried skill; negative means it was harmful.
* Every arm at every horizon is reported. Nothing is selected on the test split.
* Three seeds (42/7/2024, DEC-028); a family is called *used* only when the 95 % moving-block
  bootstrap interval excludes zero at all three seeds.

Caveat stated in the report: the families overlap in information (a lag is yesterday's
instantaneous value), so a small dMAE for `instantaneous` means "the lag/rolling block
already contains it", not "the measurement is useless".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import eval as E
from .models import make_model

FAMILIES = ("instantaneous", "lag", "rolling", "calendar")
SEEDS = (42, 7, 2024)
HORIZONS = (1, 3, 6, 12, 24)
PARAM = "flow_speed_kms"


def family_map(registry: pd.DataFrame) -> dict[str, list[str]]:
    """{family: [feature, ...]} for the four default families (geomagnetic excluded)."""
    reg = registry[registry["family"].isin(FAMILIES)]
    return {fam: reg.loc[reg["family"] == fam, "feature"].tolist() for fam in FAMILIES}


def arm_columns(feature_cols: list[str], fam: dict[str, list[str]],
                removed: str | None) -> list[str]:
    """Feature list for one arm; ``removed=None`` is the full set."""
    if removed is None:
        return list(feature_cols)
    drop = set(fam.get(removed, []))
    return [c for c in feature_cols if c not in drop]


def _slice(splits: dict, cols: list[str], target: str, param: str):
    """Rows with a finite target and current value, as residuals use y(t) as the base."""
    out = {}
    for name in ("train", "val", "test"):
        df = splits[name]
        ok = df[target].notna() & df[param].notna()
        sub = df.loc[ok]
        out[name] = {
            "X": sub[cols].astype(float),   # DataFrame keeps feature names (warning-free fits)
            "y": sub[target].to_numpy(dtype=float),
            "base": sub[param].to_numpy(dtype=float),
            "ts": sub["timestamp_utc"].to_numpy(),
        }
    return out


def run_ablation(splits: dict, feature_cols: list[str], fam: dict[str, list[str]],
                 param: str = PARAM, horizons=HORIZONS, seeds=SEEDS) -> tuple[pd.DataFrame, dict]:
    """Fit every arm and return the long results table plus a summary dict.

    Both splits are scored: test is the reported number, validation is what a feature-set
    change would have to be decided on (DEC-006). Both are reported for every arm.
    """
    arms = [None] + list(FAMILIES)
    rows: list[dict] = []
    for h in horizons:
        target = f"target_{param}_{h}h"
        for seed in seeds:
            abs_err: dict[str | None, dict[str, np.ndarray]] = {}
            mae_by_arm: dict[str | None, dict[str, float]] = {}
            ts_ref: dict[str, np.ndarray] = {}
            n_rows: dict[str, int] = {}
            for arm in arms:
                cols = arm_columns(feature_cols, fam, arm)
                d = _slice(splits, cols, target, param)
                model = make_model("lightgbm", seed=seed)
                model.fit(d["train"]["X"], d["train"]["y"] - d["train"]["base"])
                abs_err[arm], mae_by_arm[arm] = {}, {}
                for sname in ("val", "test"):
                    p = model.predict(d[sname]["X"]) + d[sname]["base"]
                    y = d[sname]["y"]
                    if sname not in ts_ref:
                        ts_ref[sname] = d[sname]["ts"]
                        n_rows[sname] = len(y)
                    elif not np.array_equal(ts_ref[sname], d[sname]["ts"]):
                        raise AssertionError(f"row set changed between arms at +{h}h")
                    abs_err[arm][sname] = np.abs(y - p)
                    mae_by_arm[arm][sname] = E.mae(y, p)
            for arm in arms[1:]:
                row = {"param": param, "horizon_h": h, "seed": seed,
                       "family_removed": arm,
                       "n_features_full": len(arm_columns(feature_cols, fam, None)),
                       "n_features_arm": len(arm_columns(feature_cols, fam, arm))}
                for sname in ("val", "test"):
                    delta = abs_err[arm][sname] - abs_err[None][sname]
                    lo, hi = E.block_bootstrap_ci_series(delta, np.mean)
                    row[f"n_{sname}"] = int(n_rows[sname])
                    row[f"mae_full_{sname}"] = mae_by_arm[None][sname]
                    row[f"mae_arm_{sname}"] = mae_by_arm[arm][sname]
                    row[f"delta_{sname}"] = float(np.mean(delta))
                    row[f"ci_low_{sname}"] = lo
                    row[f"ci_high_{sname}"] = hi
                    row[f"significant_{sname}"] = bool(
                        np.isfinite(lo) and np.isfinite(hi) and not (lo <= 0.0 <= hi))
                rows.append(row)
    tab = pd.DataFrame(rows)
    summary = {
        "param": param,
        "learner": "lightgbm",
        "residual_target": True,
        "horizons_h": list(horizons),
        "seeds": list(seeds),
        "families_removed": list(FAMILIES),
        "n_features_full": len(feature_cols),
        "n_features_by_family": {k: len(v) for k, v in fam.items()},
        "statistic": "dMAE = MAE(without family) - MAE(all), paired per split",
        "positive_means": "the removed family carried skill",
        "seeds_significant_test": _seed_summary(tab, "test"),
        "seeds_significant_val": _seed_summary(tab, "val"),
        "max_abs_seed_spread_test": float(
            (tab.groupby(["horizon_h", "family_removed"])["delta_test"]
                .agg(lambda s: s.max() - s.min())).max()),
        "max_abs_seed_spread_val": float(
            (tab.groupby(["horizon_h", "family_removed"])["delta_val"]
                .agg(lambda s: s.max() - s.min())).max()),
    }
    return tab, summary


def _seed_summary(tab: pd.DataFrame, split: str) -> list[dict]:
    out = []
    for (h, fam_name), g in tab.groupby(["horizon_h", "family_removed"], sort=True):
        d = g[f"delta_{split}"]
        sig = g[f"significant_{split}"]
        out.append({
            "horizon_h": int(h), "family_removed": fam_name,
            "delta_mean": float(d.mean()),
            "delta_min": float(d.min()),
            "delta_max": float(d.max()),
            "n_seeds": int(len(g)),
            "n_significant": int(sig.sum()),
            "significant_all_seeds": bool(sig.all() and (d > 0).all()),
            "harmful_all_seeds": bool(sig.all() and (d < 0).all()),
        })
    return out


def save(tab: pd.DataFrame, summary: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out_dir / "feature_ablation.csv", index=False)
    with open(out_dir / "feature_ablation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
