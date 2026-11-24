"""Stage 03: independent verification — recompute every metric from saved predictions."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vssc_sw.config import paths
from vssc_sw.evaluation.metrics import compute_metrics

TOL = 1e-9


def main():
    P = paths()
    checks = []
    failures = []

    def check(name, cond, detail=""):
        checks.append({"name": name, "pass": bool(cond), "detail": detail})
        if not cond:
            failures.append(name)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)

    # 1) recompute all tree/deep/ensemble/persistence metrics from predictions
    pred_files = sorted((P["predictions"]).glob("*_test.parquet"))
    n_recomputed = 0
    for pf in pred_files:
        tag = pf.name.replace("_test.parquet", "")
        mf = P["metrics"] / f"{tag}_metrics.json"
        if not mf.exists():
            # ensemble metrics stored as ensemble_{h}h_metrics.json with nested splits
            continue
        with open(mf) as f:
            rec = json.load(f)
        pred = pd.read_parquet(pf)
        recomputed = compute_metrics(pred["y_true"], pred["y_pred"])
        stored = rec.get("splits", {}).get("test") or rec.get("test")
        if stored is None:
            continue
        d_mae = abs(recomputed["MAE"] - stored["MAE"])
        d_r2 = abs(recomputed["R2"] - stored["R2"])
        check(f"recompute {tag}", d_mae < TOL and d_r2 < TOL,
              f"dMAE={d_mae:.2e} dR2={d_r2:.2e}")
        n_recomputed += 1
    check("recomputed_at_least_15_tags", n_recomputed >= 15, f"n={n_recomputed}")

    # 2) CRIT-1 regression: RF horizons must differ
    maes = []
    for h in (1, 3, 6):
        with open(P["metrics"] / f"random_forest_{h}h_metrics.json") as f:
            maes.append(json.load(f)["splits"]["test"]["MAE"])
    check("crit1_rf_horizons_distinct", len(set(maes)) == 3, f"maes={maes}")

    # 3) predictions have expected row counts + no NaN (accept single y_pred or multi y_pred_* cols)
    for pf in pred_files:
        pred = pd.read_parquet(pf)
        pcols = [c for c in pred.columns if c == "y_pred" or c.startswith("y_pred_")]
        ok = ("y_true" in pred.columns and pcols and len(pred) > 0
              and pred["y_true"].notna().all() and pred[pcols].notna().all().all())
        check(f"pred_clean {pf.name}", bool(ok), f"n={len(pred)} pcols={pcols}")

    # 4) split integrity from stage01 report
    with open(P["logs"] / "stage01_prepare_omni.json") as f:
        s1 = json.load(f)
    tr_e = pd.Timestamp(s1["splits"]["train"]["end"])
    va_s = pd.Timestamp(s1["splits"]["val"]["start"])
    va_e = pd.Timestamp(s1["splits"]["val"]["end"])
    te_s = pd.Timestamp(s1["splits"]["test"]["start"])
    check("chronological_splits", tr_e < va_s and va_e < te_s,
          f"train_end={tr_e} val=[{va_s},{va_e}] test_start={te_s}")

    # 5) persistence beats nothing-claim sanity: persistence MAE > 0 and defined
    for h in (1, 3, 6):
        with open(P["metrics"] / f"persistence_{h}h_metrics.json") as f:
            p = json.load(f)
        check(f"persistence_{h}h_defined", p["test"]["MAE"] > 0,
              f"MAE={p['test']['MAE']:.3f}")

    # 6) conformal coverage recorded (if stage 07 ran)
    uc = P["metrics"] / "uncertainty_conformal.json"
    if uc.exists():
        with open(uc) as f:
            u = json.load(f)
        for tag, r in u.items():
            check(f"conformal_{tag}_coverage_ok",
                  0.75 <= r["test_coverage"] <= 0.99,
                  f"coverage={r['test_coverage']:.3f} nominal={r['nominal_coverage']}")

    report = {"n_checks": len(checks), "n_failed": len(failures),
              "failed": failures, "checks": checks}
    with open(P["logs"] / "verification_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nVERIFICATION: {len(checks) - len(failures)}/{len(checks)} passed")
    if failures:
        print("FAILED:", failures)
        sys.exit(1)
    print("STAGE 03 OK")


if __name__ == "__main__":
    main()
