"""Stage 18 — AIA cadence gate: daily imagery at +24/48/72/96 h.

Outcome decides whether a 6 h cadence download is requested (DEC-009).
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
from vssc_sw.v2.aia import align_aia, paired_block_delta  # noqa: E402
from vssc_sw.v2.dataset import build_all, load_omni  # noqa: E402
from vssc_sw.v2.models import make_model  # noqa: E402

HORIZONS = (24, 48, 72, 96)


def main():
    P = paths()
    exp = P["results"] / "exp_07_aia_gate"
    exp.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print("STAGE 18 — AIA cadence gate (existing 24 h imagery)", flush=True)
    print("=" * 70, flush=True)

    omni = load_omni()
    aia = pd.read_parquet(P["processed"] / "aia_features.parquet")
    aligned = align_aia(omni, aia)
    print(f"[align] rows={len(aligned)} with_image={aligned['has_image'].mean():.3f}", flush=True)

    ds = build_all(horizons=list(HORIZONS), save=False, verbose=False)
    aia_cols = [c for c in aligned.columns if c.startswith(("c193_", "c211_"))]
    core_cols = ds["feature_cols"]

    rows, summary = [], {}
    for h in HORIZONS:
        target = f"target_flow_speed_kms_{h}h"
        task = {}
        for s in ("train", "val", "test"):
            df = ds["splits"][s].merge(aligned, on="timestamp_utc", how="left")
            df = df.dropna(subset=[target])
            task[s] = df[df["has_image"]]
        Xtr = task["train"][core_cols]
        atr = task["train"][aia_cols]
        ytr = task["train"][target].to_numpy()
        Xva, ava = task["val"][core_cols], task["val"][aia_cols]
        yva = task["val"][target].to_numpy()
        Xte, ate = task["test"][core_cols], task["test"][aia_cols]
        yte = task["test"][target].to_numpy()

        m_core = make_model("lightgbm").fit(Xtr, ytr)
        m_aia = make_model("lightgbm").fit(pd.concat([Xtr, atr], axis=1), ytr)
        p_core = m_core.predict(Xte)
        p_aia = m_aia.predict(pd.concat([Xte, ate], axis=1))
        # same rows for both: AIA columns present and core finite
        ok = np.isfinite(p_core) & np.isfinite(p_aia) & np.isfinite(yte)
        delta = paired_block_delta(yte[ok], p_core[ok], p_aia[ok])

        task_out = {
            "n_train": int(len(Xtr)), "n_test": int(ok.sum()),
            "core": E.metrics(yte[ok], p_core[ok]),
            "core_aia": E.metrics(yte[ok], p_aia[ok]),
            "delta": delta,
            "persistence": E.metrics(yte[ok], task["test"]["flow_speed_kms"].to_numpy()[ok]),
        }
        rows.append({"horizon_h": h, "model": "omni", **task_out["core"],
                     "n": task_out["core"]["n"]})
        rows.append({"horizon_h": h, "model": "omni+aia", **task_out["core_aia"],
                     "n": task_out["core_aia"]["n"]})
        summary[f"{h}h"] = task_out
        print(f"[aia-gate +{h:2d}h] omni MAE={task_out['core']['MAE']:.3f}  "
              f"omni+aia MAE={task_out['core_aia']['MAE']:.3f}  "
              f"delta={delta['delta_mae']:+.3f} [{delta['ci_low']:+.3f},{delta['ci_high']:+.3f}] "
              f"sig={delta['significant']}  n={ok.sum()}", flush=True)

    pd.DataFrame(rows).to_csv(exp / "aia_gate_metrics.csv", index=False)
    # decision rule: AIA accepted only if it is significantly better at >= 2 of 4 horizons
    wins = sum(1 for v in summary.values()
               if v["delta"]["significant"] and v["delta"]["delta_mae"] < 0)
    decision = {
        "horizons_tested": list(HORIZONS),
        "significant_aia_wins": wins,
        "rule": "AIA kept if it significantly improves >= 2 of 4 horizons",
        "verdict": "keep_daily_cadence" if wins >= 2 else "request_6h_download",
    }
    summary["decision"] = decision
    with open(exp / "aia_gate.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(decision, indent=2), flush=True)
    print("STAGE 18 OK", flush=True)


if __name__ == "__main__":
    main()
