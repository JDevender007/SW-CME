"""Stage 18b — seed robustness of the AIA gate headline (DEC-025).

The gate in stage 18 uses a single LightGBM seed. If the +72/+96 h gain from cycle-removed
AIA is a real effect it should survive reseeding; if it is a lucky split it will not.
Three seeds, identical rows, paired moving-block bootstrap on each.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import eval as E  # noqa: E402
from vssc_sw.v2.aia import add_relative_features, align_aia, paired_block_delta  # noqa: E402
from vssc_sw.v2.dataset import build_all, load_omni  # noqa: E402
from vssc_sw.v2.models import make_model  # noqa: E402

HORIZONS = (24, 48, 72, 96)
SEEDS = (42, 7, 2024)


def main():
    P = paths()
    exp = P["results"] / "exp_07_aia_gate"
    exp.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print("STAGE 18b — seed robustness of the AIA gate", flush=True)
    print("=" * 70, flush=True)

    omni = load_omni()
    aia = pd.read_parquet(P["processed"] / "aia_features.parquet")
    aligned = align_aia(omni, add_relative_features(aia))
    rel_cols = [c for c in aligned.columns
                if c.startswith(("c193_", "c211_")) and c.endswith("_rel")]

    ds = build_all(horizons=list(HORIZONS), save=False, verbose=False)
    core = ds["feature_cols"]

    rows = []
    for h in HORIZONS:
        tgt = f"target_flow_speed_kms_{h}h"
        task = {}
        for s in ("train", "val", "test"):
            df = (ds["splits"][s].merge(aligned, on="timestamp_utc", how="left")
                  .dropna(subset=[tgt]))
            task[s] = df[df["has_image"]]
        ytr = task["train"][tgt].to_numpy()
        yte = task["test"][tgt].to_numpy()
        Xtr, Xte = task["train"][core], task["test"][core]
        XtrR, XteR = task["train"][core + rel_cols], task["test"][core + rel_cols]
        for seed in SEEDS:
            mc = make_model("lightgbm", seed=seed).fit(Xtr, ytr)
            mr = make_model("lightgbm", seed=seed).fit(XtrR, ytr)
            pc, pr = mc.predict(Xte), mr.predict(XteR)
            ok = np.isfinite(pc) & np.isfinite(pr) & np.isfinite(yte)
            d = paired_block_delta(yte[ok], pc[ok], pr[ok])
            rec = {"horizon_h": h, "seed": seed,
                   "core_MAE": E.metrics(yte[ok], pc[ok])["MAE"],
                   "rel_MAE": E.metrics(yte[ok], pr[ok])["MAE"],
                   "delta": d["delta_mae"], "ci_low": d["ci_low"],
                   "ci_high": d["ci_high"], "significant": d["significant"]}
            rows.append(rec)
            print(f"[seed {seed:4d}] +{h:2d}h core={rec['core_MAE']:7.3f} "
                  f"rel={rec['rel_MAE']:7.3f} delta={d['delta_mae']:+7.3f} "
                  f"[{d['ci_low']:+.3f},{d['ci_high']:+.3f}] sig={d['significant']}",
                  flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(exp / "seed_robustness.csv", index=False)
    agg = out.groupby("horizon_h").agg(
        delta_mean=("delta", "mean"), delta_min=("delta", "min"),
        delta_max=("delta", "max"), n_significant=("significant", "sum")).reset_index()
    agg.to_csv(exp / "seed_robustness_summary.csv", index=False)
    print("\n" + agg.to_string(index=False), flush=True)
    print("STAGE 18b OK", flush=True)


if __name__ == "__main__":
    main()
