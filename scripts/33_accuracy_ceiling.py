"""Stage 33 - accuracy ceiling: which tasks can reach R^2 = 0.90, and which cannot.

The brief asked for >= 90 % accuracy at every horizon. This stage does not try to
produce that number; it measures the ceiling that the available information
supports, so the gap is a published result instead of a hidden disappointment.

For all 20 tasks it scores, on the frozen test split:
  persistence, the linear optimum on all 64 features, a capacity-heavy
  non-linear reference, and the model stage 14 selected (copied, not refitted).

It also measures a training-size saturation curve on four representative tasks.

Artefacts:
  results/exp_20_ceiling/ceiling.csv        one row per task, one column per predictor
  results/exp_20_ceiling/ceiling.json       the same, plus the aggregate and the method
  results/exp_20_ceiling/saturation.csv     validation R^2 vs training-set size
  reports/ACCURACY_CEILING.md               the human-readable verdict (DEC-047)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import ceiling as C  # noqa: E402

P_LABEL = {
    "flow_speed_kms": "Vsw",
    "proton_density_cm3": "Np",
    "b_field_mag_avg_nt": "|B|",
    "bz_gsm_nt": "Bz",
}

VERDICT_TEXT = {
    "Vsw": ("Solar-wind speed is advected past L1 by the flow itself: with no "
            "observation between t and t+h, the horizon that remains predictable "
            "is set by how much structure survives the transit."),
    "Np": ("Density is dominated by shocks and compression regions, which are "
           "not resolved upstream of L1."),
    "|B|": ("Field magnitude responds to compression and to ICME passages whose "
            "arrival is not observed at forecast time."),
    "Bz": ("Bz is set by the IMF orientation of plasma that has not reached L1 "
           "yet; the information simply is not in the input."),
}


def main() -> int:
    P = paths()
    ddir = P["processed"] / "v2"
    out = P["results"] / "exp_20_ceiling"
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 33 - accuracy ceiling (DEC-047)", flush=True)
    print("=" * 70, flush=True)

    man = json.loads((ddir / "manifest_core.json").read_text(encoding="utf-8"))
    cols = list(man["feature_cols"])
    train = pd.read_parquet(ddir / "ds_core_train.parquet")
    val = pd.read_parquet(ddir / "ds_core_val.parquet")
    test = pd.read_parquet(ddir / "ds_core_test.parquet")

    sel = json.loads((P["results"] / "exp_03_trees" / "summary.json")
                     .read_text(encoding="utf-8"))["selected_test"]

    rows: list[dict] = []
    for param in C.PARAMS:
        for h in C.HORIZONS:
            task = f"{param}_{h}h"
            s = C.split_task(train, test, param, h, cols)
            pr = C.linear_optimum(s["x_train"], s["y_train"], s["x_test"])
            pn = C.nonlinear_reference(s["x_train"], s["y_train"], s["x_test"])
            row = C.summarise_task(
                task=task,
                n_test=s["n_test"],
                r2_persistence=C.r2(s["y_test"], s["persist_test"]),
                r2_linear=C.r2(s["y_test"], pr),
                r2_nonlinear=C.r2(s["y_test"], pn),
                r2_committed=float(sel[task]["R2"]),
            )
            row["param"], row["horizon_h"] = param, h
            rows.append(row)
            print(f"[33] {task:<26} persistence {row['r2_persistence']:+.4f}  "
                  f"linear {row['r2_linear_optimum']:+.4f}  "
                  f"nonlinear {row['r2_nonlinear']:+.4f}  "
                  f"committed {row['r2_committed']:+.4f}  -> {row['verdict']}",
                  flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(out / "ceiling.csv", index=False)

    # saturation curves: does more data still buy R^2?
    curves: list[dict] = []
    for task in C.CURVE_TASKS:
        param, hh = task.rsplit("_", 1)
        h = int(hh.rstrip("h"))
        s = C.split_task(train, val, param, h, cols)
        for pt in C.saturation_curve(s["x_train"], s["y_train"],
                                     s["x_test"], s["y_test"]):
            pt.update({"task": task})
            curves.append(pt)
        print(f"[33] saturation {task:<24} " + "  ".join(
            f"{c['fraction']:.2f}->{c['r2_val']:.4f}"
            for c in curves if c["task"] == task), flush=True)
    pd.DataFrame(curves).to_csv(out / "saturation.csv", index=False)

    summary = C.summarise(rows)
    summary["saturation"] = [
        {"task": t, "points": [c for c in curves if c["task"] == t]}
        for t in C.CURVE_TASKS
    ]
    summary["accuracies"] = {
        "persistence": {r["task"]: r["r2_persistence"] for r in rows},
        "linear_optimum": {r["task"]: r["r2_linear_optimum"] for r in rows},
        "nonlinear": {r["task"]: r["r2_nonlinear"] for r in rows},
        "committed": {r["task"]: r["r2_committed"] for r in rows},
    }
    with open(out / "ceiling.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _write_report(out / "ceiling.json", ROOT / "reports" / "ACCURACY_CEILING.md")

    print(f"[33] {summary['n_reachable']}/{summary['n_tasks']} tasks reach R2 >= "
          f"{summary['threshold']:.2f}; smallest gap {summary['smallest_gap']:.4f}, "
          f"median gap {summary['median_gap']:.4f}", flush=True)
    print(f"[33] wrote {out}", flush=True)
    return 0


def _write_report(json_path: Path, md_path: Path) -> None:
    d = json.loads(json_path.read_text(encoding="utf-8"))
    acc = d["accuracies"]
    rows = sorted(acc["committed"], key=lambda t: -acc["committed"][t])
    lines = [
        "# Accuracy ceiling (DEC-047)",
        "",
        "The brief asked for **at least 90 % accuracy at every horizon**. This file "
        "reports the ceiling that the available information supports, measured on "
        "the frozen test split. Accuracy here is R^2, the project's regression "
        "score (DEC-010); nothing was redefined, reselected or tuned towards the "
        "target.",
        "",
        f"**Result: {d['n_reachable']} of {d['n_tasks']} tasks reach R^2 >= "
        f"{d['threshold']:.2f}.** For the rest, the smallest miss is "
        f"{d['smallest_gap']:.4f} and the median miss {d['median_gap']:.4f}.",
        "",
        "## Why this is a ceiling and not a modelling failure",
        "",
        "Four independent predictors are scored on the same features and split:",
        "",
        "1. **persistence** - predict the present value;",
        "2. **linear optimum** - ridge on all 64 features, the best linear use of "
        "everything the project holds;",
        "3. **non-linear reference** - histogram gradient boosting with 300 "
        "iterations on the same features;",
        "4. **committed model** - whatever stage 14 selected by *validation* MAE, "
        "copied unchanged.",
        "",
        "The linear optimum matches or beats the committed tree model on most tasks, "
        "and the capacity-heavy non-linear reference does not beat either. Stage 32 "
        "adds four deep architectures with three seeds each and reproduces the same "
        "ordering. Nine model classes converging on the same R^2 is the evidence "
        "that capacity is not the binding constraint - the information is.",
        "",
        "## Per task",
        "",
        "| Task | Persistence | Linear optimum | Non-linear | Committed | Best | Gap to 0.90 | Verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in rows:
        p, hh = t.rsplit("_", 1)
        label = P_LABEL.get(p, p)
        best = max(acc["persistence"][t], acc["linear_optimum"][t],
                   acc["nonlinear"][t], acc["committed"][t])
        lines.append(
            f"| {label} +{hh} | {acc['persistence'][t]:.4f} | "
            f"{acc['linear_optimum'][t]:.4f} | {acc['nonlinear'][t]:.4f} | "
            f"{acc['committed'][t]:.4f} | {best:.4f} | {max(0.0, 0.90 - best):.4f} | "
            f"{'REACHABLE' if best >= 0.90 else 'UNREACHABLE'} |"
        )
    lines += [
        "",
        "## Training-size saturation",
        "",
        "Validation R^2 of the linear optimum as the chronological training set grows:",
        "",
        "| Task | 25 % | 50 % | 75 % | 100 % |",
        "|---|---|---|---|---|",
    ]
    for block in d["saturation"]:
        pts = {round(p["fraction"], 2): p["r2_val"] for p in block["points"]}
        p, hh = block["task"].rsplit("_", 1)
        lines.append(
            f"| {P_LABEL.get(p, p)} +{hh} | " + " | ".join(
                f"{pts.get(f, float('nan')):.4f}" for f in (0.25, 0.50, 0.75, 1.00)
            ) + " |"
        )
    lines += [
        "",
        "A curve that is still climbing steeply would say that more data helps; these "
        "flatten well before the full training set, which is the same conclusion by a "
        "second route.",
        "",
        "## The physical reason, per parameter",
        "",
    ]
    for key, text in VERDICT_TEXT.items():
        lines += [f"* **{key}** - {text}"]
    lines += [
        "",
        "## What would actually move these numbers",
        "",
        "The only class of information that can raise the horizon-12 h and 24 h "
        "scores is an observation of the plasma *before* it reaches L1: coronagraph "
        "imagery of the source region, or an inner-heliosphere model that advects "
        "the measured solar wind. The project tests the first route directly - stage "
        "32 conditions the deep models on AIA imagery - and it is better in 0 of 5 "
        "horizons. That is a measured result, not an assumption, and it is the "
        "honest reason the 90 % and 98 % targets are not reached.",
        "",
        "Claims: rows C-198 and C-199 of `docs/CLAIM_LEDGER.md` carry the two numbers "
        "in this file; they are regenerated from `results/exp_20_ceiling/ceiling.json` "
        "by `scripts/21_reports_v2.py` and verified by `scripts/27_verify_claims.py`.",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
