"""Stage 12 — build the v2 dataset (4 parameters x 5 horizons), manifests and feature table."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2.dataset import (  # noqa: E402
    GEOMAGNETIC_INDICES, HORIZONS_T1, PARAMS, build_all, load_omni,
    write_model_input_features,
)

# OMNI documented missing / fill sentinels (NASA OMNI documentation)
FILL_CANDIDATES = (9999.9, 99999.9, 999999.9, 9999999.9, -9999.9, 999.9, 99.9)


def quality_report() -> dict:
    omni = load_omni()
    rep = {"n_rows": int(len(omni)),
           "start": str(omni["timestamp_utc"].min()), "end": str(omni["timestamp_utc"].max()),
           "duplicate_timestamps": int(omni["timestamp_utc"].duplicated().sum()),
           "columns": {}}
    for c in omni.columns:
        if omni[c].dtype.kind not in "fi":
            continue
        s = pd.to_numeric(omni[c], errors="coerce")
        fill_hits = {str(v): int((s == v).sum()) for v in FILL_CANDIDATES if int((s == v).sum()) > 0}
        rep["columns"][c] = {
            "nan": int(s.isna().sum()),
            "min": float(s.min()), "max": float(s.max()),
            "p001": float(s.quantile(0.001)), "p999": float(s.quantile(0.999)),
            "fill_value_hits": fill_hits,
            "physically_extreme": bool(
                (c == "flow_speed_kms" and (s.max() > 2000 or s.min() < 100)) or
                (c == "proton_density_cm3" and (s.max() > 500 or s.min() < 0)) or
                (c == "b_field_mag_avg_nt" and s.max() > 200)),
        }
    # fractional-zero check for the geomagnetic indices (they are excluded from the
    # default feature set but still reported because the ablation uses them)
    for c in GEOMAGNETIC_INDICES:
        if c in omni.columns:
            rep["columns"][c]["frac_zero"] = float(
                (pd.to_numeric(omni[c], errors="coerce") == 0).mean())
    return rep


def main():
    P = paths()
    P["processed"].joinpath("v2").mkdir(parents=True, exist_ok=True)
    exp = P["results"] / "exp_01_dataset"
    exp.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 12 — v2 dataset build (4 params x horizons 1/3/6/12/24 h)", flush=True)
    print("=" * 70, flush=True)

    qr = quality_report()
    with open(exp / "data_quality_omni.json", "w", encoding="utf-8") as f:
        json.dump(qr, f, indent=2)
    print(f"[quality] rows={qr['n_rows']} duplicate_ts={qr['duplicate_timestamps']}", flush=True)
    flagged = [c for c, d in qr["columns"].items() if d.get("physically_extreme")]
    print(f"[quality] physically extreme columns flagged (kept, not deleted): {flagged}", flush=True)

    ds = build_all(horizons=HORIZONS_T1, include_geomagnetic=False, save=True)
    feat_csv = write_model_input_features(ROOT / "MODEL_INPUT_FEATURES.csv")
    print(f"[features] MODEL_INPUT_FEATURES.csv rows={len(feat_csv)}", flush=True)

    # summary table of target coverage per split
    rows = []
    for sname, part in ds["splits"].items():
        for p, meta in PARAMS.items():
            for h in HORIZONS_T1:
                col = f"target_{p}_{h}h"
                rows.append({"split": sname, "param": p, "horizon_h": h,
                             "n": int(part[col].notna().sum()),
                             "mean": float(part[col].mean()),
                             "std": float(part[col].std())})
    pd.DataFrame(rows).to_csv(exp / "target_coverage.csv", index=False)

    # leakage assertions, written as evidence
    checks = []
    feat = ds["feature_cols"]
    checks.append(("no_geomagnetic_features", not (set(feat) & set(GEOMAGNETIC_INDICES))))
    checks.append(("no_target_in_features", not any(c.startswith("target_") for c in feat)))
    tr, va, te = ds["splits"]["train"], ds["splits"]["val"], ds["splits"]["test"]
    checks.append(("train_before_val", tr["timestamp_utc"].max() < va["timestamp_utc"].min()))
    checks.append(("val_before_test", va["timestamp_utc"].max() < te["timestamp_utc"].min()))
    max_h = max(HORIZONS_T1)
    for sname, part in (("train", tr), ("val", va)):
        end = part["timestamp_utc"].max()
        for p in PARAMS:
            col = f"target_{p}_{max_h}h"
            ok = bool(((part["timestamp_utc"] + pd.Timedelta(max_h, unit="h") <= end) |
                       part[col].isna()).all())
            checks.append((f"embargo_{sname}_{p}", ok))
    bad = [c for c, ok in checks if not ok]
    with open(exp / "leakage_checks_stage12.json", "w", encoding="utf-8") as f:
        json.dump({"checks": [{"name": n, "passed": bool(v)} for n, v in checks],
                   "n_checks": len(checks), "n_failed": len(bad)}, f, indent=2)
    assert not bad, f"leakage checks failed: {bad}"

    summary = {
        "n_features": len(feat),
        "feature_cols": feat,
        "splits": {k: {"n": int(len(v)),
                       "start": str(v["timestamp_utc"].min()),
                       "end": str(v["timestamp_utc"].max())}
                   for k, v in ds["splits"].items()},
        "horizons_h": list(HORIZONS_T1),
        "params": list(PARAMS),
        "excluded_default": list(GEOMAGNETIC_INDICES),
        "leakage_checks": len(checks),
        "leakage_failed": len(bad),
    }
    with open(exp / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary["splits"], indent=2), flush=True)
    print(f"[done] {len(feat)} features, {len(checks)} leakage checks, 0 failed", flush=True)
    print("STAGE 12 OK", flush=True)


if __name__ == "__main__":
    main()
