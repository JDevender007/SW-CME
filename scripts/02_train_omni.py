"""Stage 02: Dataset A — tree models per horizon + persistence + ensemble (CRIT-1 fixed)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vssc_sw.config import paths
from vssc_sw.models.ensemble import ensemble_rf_xgb, persistence_baseline
from vssc_sw.models.train import train_trees


def main():
    P = paths()
    print("=" * 60, flush=True)
    print("STAGE 02 — Dataset A: per-horizon tree training (CRIT-1 fix)", flush=True)
    print("=" * 60, flush=True)
    train_trees()  # trains and persists the per-horizon models
    pers = persistence_baseline()
    ens = ensemble_rf_xgb()
    # cross-horizon distinctness check (CRIT-1 regression guard)
    maes = {}
    for h in (1, 3, 6):
        with open(P["metrics"] / f"random_forest_{h}h_metrics.json") as f:
            maes[h] = json.load(f)["splits"]["test"]["MAE"]
    distinct = not (maes[1] == maes[3] == maes[6])
    summary = {
        "crit1_fixed": distinct,
        "rf_test_mae_by_horizon": maes,
        "persistence_test_mae": {h: pers[f"persistence_{h}h"]["test"]["MAE"] for h in (1, 3, 6)},
        "ensemble_test_mae": {h: ens[f"ensemble_{h}h"]["test"]["MAE"] for h in (1, 3, 6)},
    }
    with open(P["logs"] / "stage02_train_omni.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    assert distinct, "CRIT-1 regression: all horizons produced identical RF test MAE"
    print("STAGE 02 OK")


if __name__ == "__main__":
    main()
