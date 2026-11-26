"""Stage 22 — CME transit-time (arrival) forecasting.

Primary label set = documented `catalog_association` matches (DEC-008); the geometric
`nearest_in_window` matches are a sensitivity analysis. Nothing is selected on test
(DEC-027): the four model forms are fixed a priori and all are reported.

`arrival.json` is the authoritative artefact. `arrival_test.csv` is a flat, numeric
summary of it; `--from-json` re-derives that summary without refitting any model, so
the CSV can be repaired/regenerated without touching a single reported number.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2.arrival import run_arrival  # noqa: E402
from vssc_sw.v2.dataset import load_omni  # noqa: E402


def write_test_csv(out: dict, exp: Path) -> pd.DataFrame:
    """Flatten the per-label-set test metrics into one numeric CSV row per model."""
    rows = []
    for label_set, res in out.items():
        for name, rec in res["models"].items():
            t = rec["test"]
            lo, hi = t["ci_mae"]
            rows.append({"label_set": label_set, "model": name,
                         "n_train": res["n"]["train"], "n_val": res["n"]["val"],
                         "n_test": res["n"]["test"],
                         "MAE": t["MAE"], "RMSE": t["RMSE"], "R2": t["R2"],
                         "Bias": t["Bias"], "ci_low": lo, "ci_high": hi,
                         "within_6h": t["within_6h"], "within_12h": t["within_12h"],
                         "within_24h": t["within_24h"],
                         "skill_vs_physics": t["skill_vs_physics"],
                         "skill_vs_median": t["skill_vs_median"]})
    tab = pd.DataFrame(rows)
    tab.to_csv(exp / "arrival_test.csv", index=False)
    return tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-json", action="store_true",
                    help="re-derive arrival_test.csv from the existing arrival.json "
                         "only (no model fitting)")
    args = ap.parse_args()

    P = paths()
    exp = P["results"] / "exp_10_cme_arrival"
    exp.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print("STAGE 22 — CME transit-time forecasting", flush=True)
    print("=" * 70, flush=True)

    if args.from_json:
        with open(exp / "arrival.json", encoding="utf-8") as f:
            out = json.load(f)
        tab = write_test_csv(out, exp)
        print(f"[summary] re-derived {len(tab)} rows from arrival.json "
              f"(no refit)", flush=True)
        print("STAGE 22 OK", flush=True)
        return

    omni = load_omni()
    model_dir = P["models"] / "v2" / "arrival"
    out = {}
    for label_set in ("primary", "all"):
        out[label_set] = run_arrival(P["cme_dir"], omni, exp, label_set=label_set,
                                     model_dir=model_dir)

    with open(exp / "arrival.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=float)

    write_test_csv(out, exp)
    print("STAGE 22 OK", flush=True)


if __name__ == "__main__":
    main()
