"""Stage 23 — CME-aware solar-wind forecasting (tests blocked claim X-001).

Adds five causally-derived "CME in transit" features to the OMNI state and asks whether
they improve the +6/+12/+24 h forecast on identical rows, with a paired moving-block
bootstrap. The features are built from the stage-22 arrival model and from CMEs already
observed at least 6 h before the forecast time.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2.cme_aware import (in_transit_features, load_arrival_model,
                                  predict_catalog_transit, run_cme_aware)  # noqa: E402
from vssc_sw.v2.dataset import build_all, load_omni  # noqa: E402


def main():
    P = paths()
    exp = P["results"] / "exp_11_cme_aware"
    exp.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print("STAGE 23 — CME-aware solar-wind forecasting", flush=True)
    print("=" * 70, flush=True)

    with open(P["results"] / "exp_10_cme_arrival" / "arrival.json", encoding="utf-8") as f:
        arrival = json.load(f)
    feature_cols = arrival["primary"]["features"]

    omni = load_omni()
    model = load_arrival_model(P["models"], label_set="primary", kind="ridge")
    catalog = pd.read_parquet(P["cme_dir"] / "cme_catalog.parquet")
    events = predict_catalog_transit(catalog, omni, model, feature_cols)
    print(f"[cme-aware] catalog CMEs with predicted transit: {len(events):,}", flush=True)
    events.to_parquet(P["processed"] / "v2" / "cme_predicted_arrivals.parquet", index=False)

    cme_feats = in_transit_features(omni["timestamp_utc"], events)
    frac = float((cme_feats["cme_n_active"] > 0).mean())
    print(f"[cme-aware] hours with >=1 CME in transit: {frac:.3f}", flush=True)

    ds = build_all(horizons=[6, 12, 24], save=False, verbose=False)
    res = run_cme_aware(ds, cme_feats, params=("flow_speed_kms",),
                        horizons=(6, 12, 24), seeds=(42, 7, 2024), residual=True)
    res_acc = run_cme_aware(ds, cme_feats,
                            params=("proton_density_cm3", "b_field_mag_avg_nt", "bz_gsm_nt"),
                            horizons=(6, 12, 24), seeds=(42,), residual=True)
    res["tasks"].update(res_acc["tasks"])
    res["n_hours_with_cme"] = {
        "any_cme_count": int((cme_feats["cme_n_active"] > 0).sum()),
        "any_cme_fraction": float((cme_feats["cme_n_active"] > 0).mean()),
        "halo_fraction": float((cme_feats["cme_halo_n_active"] > 0).mean()),
        "n_hours": int(len(cme_feats)),
    }

    with open(exp / "cme_aware.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=float)

    rows = []
    for k, t in res["tasks"].items():
        rows.append({"task": k, "param": t["param"], "horizon_h": t["horizon_h"],
                     "n_test": t["n_test"], "delta_mean": t["delta_mean"],
                     "delta_min": t["delta_min"], "delta_max": t["delta_max"],
                     "n_significant": t["n_significant"], "n_seeds": t["n_seeds"],
                     "frac_test_with_cme_in_transit": t["frac_test_with_cme_in_transit"]})
    pd.DataFrame(rows).to_csv(exp / "cme_aware_test.csv", index=False)
    print("STAGE 23 OK", flush=True)


if __name__ == "__main__":
    main()
