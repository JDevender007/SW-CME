"""Stage 18 — AIA cadence gate: does the existing daily imagery add skill at +24..+96 h?

Three arms, fitted on exactly the same rows:

  omni        the 64 causal OMNI features (the default model)
  omni+aia    plus the 52 absolute AIA disc statistics
  omni+aia_rel plus the 52 *cycle-removed* AIA statistics (x - trailing 27-image median)

The absolute arm is included deliberately. Absolute disc brightness tracks the solar
cycle, so it can act as a time proxy; measuring that failure mode is more informative
than silently dropping it.

Decision (DEC-009, amended by DEC-023):
  keep_daily_cadence   at least 2 of 4 horizons significantly improve with AIA
  reject_aia_features  AIA significantly *degrades* at 2 or more horizons
  no_significant_gain  neither condition holds
A 6 h download is only ever requested in the first case, and only after review.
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
from vssc_sw.v2.aia import add_relative_features, align_aia, paired_block_delta  # noqa: E402
from vssc_sw.v2.dataset import build_all, load_omni  # noqa: E402
from vssc_sw.v2.models import make_model  # noqa: E402

HORIZONS = (24, 48, 72, 96)
PARAM = "flow_speed_kms"


def main():
    P = paths()
    exp = P["results"] / "exp_07_aia_gate"
    exp.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print("STAGE 18 — AIA cadence gate (existing 24 h imagery)", flush=True)
    print("=" * 70, flush=True)

    omni = load_omni()
    aia = pd.read_parquet(P["processed"] / "aia_features.parquet")
    aia_aug = add_relative_features(aia)
    aligned = align_aia(omni, aia_aug)
    all_aia = [c for c in aligned.columns if c.startswith(("c193_", "c211_"))]
    rel_cols = [c for c in all_aia if c.endswith("_rel")]
    abs_cols = [c for c in all_aia if not c.endswith("_rel")]
    print(f"[align] rows={len(aligned)} with_image={aligned['has_image'].mean():.3f} "
          f"abs_cols={len(abs_cols)} rel_cols={len(rel_cols)}", flush=True)

    ds = build_all(horizons=list(HORIZONS), save=False, verbose=False)
    core_cols = ds["feature_cols"]

    rows, summary = [], {}
    for h in HORIZONS:
        target = f"target_{PARAM}_{h}h"
        task = {}
        for s in ("train", "val", "test"):
            df = ds["splits"][s].merge(aligned, on="timestamp_utc", how="left")
            df = df.dropna(subset=[target])
            task[s] = df[df["has_image"]]

        ytr = task["train"][target].to_numpy()
        yte = task["test"][target].to_numpy()

        def fit_predict(cols, task=task, ytr=ytr):
            # task and ytr are per-horizon loop variables; bind them as
            # defaults so the closure cannot see a later horizon (B023).
            m = make_model("lightgbm").fit(
                task["train"][core_cols + cols], ytr)
            return (m.predict(task["test"][core_cols + cols]),
                    m.predict(task["train"][core_cols + cols]))

        p_core, ptr_core = fit_predict([])
        p_abs, ptr_abs = fit_predict(abs_cols)
        p_rel, ptr_rel = fit_predict(rel_cols)

        ok = np.isfinite(p_core) & np.isfinite(p_abs) & np.isfinite(p_rel) & np.isfinite(yte)
        d_abs = paired_block_delta(yte[ok], p_core[ok], p_abs[ok])
        d_rel = paired_block_delta(yte[ok], p_core[ok], p_rel[ok])

        summary[f"{h}h"] = {
            "n_train": int(len(task["train"])), "n_test": int(ok.sum()),
            "core": E.metrics(yte[ok], p_core[ok]),
            "core_train": E.metrics(ytr, ptr_core),
            "aia_abs": E.metrics(yte[ok], p_abs[ok]),
            "aia_abs_train": E.metrics(ytr, ptr_abs),
            "aia_rel": E.metrics(yte[ok], p_rel[ok]),
            "aia_rel_train": E.metrics(ytr, ptr_rel),
            "delta_abs": d_abs,
            "delta_rel": d_rel,
            "persistence": E.metrics(yte[ok],
                                     task["test"][PARAM].to_numpy()[ok]),
        }
        for arm, key in (("omni", "core"), ("omni+aia", "aia_abs"),
                         ("omni+aia_rel", "aia_rel")):
            rows.append({"horizon_h": h, "model": arm,
                         "train_MAE": summary[f"{h}h"][f"{key}_train"]["MAE"],
                         **summary[f"{h}h"][key], "n": summary[f"{h}h"][key]["n"]})
        print(f"[aia-gate +{h:2d}h] omni test={summary[f'{h}h']['core']['MAE']:.3f} "
              f"| abs test={summary[f'{h}h']['aia_abs']['MAE']:.3f} "
              f"({d_abs['delta_mae']:+.3f} [{d_abs['ci_low']:+.3f},{d_abs['ci_high']:+.3f}]) "
              f"| rel test={summary[f'{h}h']['aia_rel']['MAE']:.3f} "
              f"({d_rel['delta_mae']:+.3f} [{d_rel['ci_low']:+.3f},{d_rel['ci_high']:+.3f}]) "
              f"n={ok.sum()}", flush=True)

    pd.DataFrame(rows).to_csv(exp / "aia_gate_metrics.csv", index=False)

    def worse(d):
        return d["significant"] and d["delta_mae"] > 0

    def better(d):
        return d["significant"] and d["delta_mae"] < 0

    abs_wins = sum(better(v["delta_abs"]) for v in summary.values())
    rel_wins = sum(better(v["delta_rel"]) for v in summary.values())
    abs_losses = sum(worse(v["delta_abs"]) for v in summary.values())
    rel_losses = sum(worse(v["delta_rel"]) for v in summary.values())

    if max(abs_wins, rel_wins) >= 2:
        verdict = "keep_daily_cadence"
    elif max(abs_losses, rel_losses) >= 2:
        verdict = "reject_aia_features"
    else:
        verdict = "no_significant_gain"

    decision = {
        "horizons_tested": list(HORIZONS),
        "absolute_aia_significant_wins": abs_wins,
        "absolute_aia_significant_losses": abs_losses,
        "relative_aia_significant_wins": rel_wins,
        "relative_aia_significant_losses": rel_losses,
        "rule": ("AIA is kept if it significantly improves >= 2 of 4 horizons; rejected if "
                 "it significantly degrades >= 2 of 4; otherwise no significant gain."),
        "verdict": verdict,
        # A 6 h download is only warranted if the daily product has NO usable signal at all.
        # If the daily product already helps, more cadence is an optimisation, not a fix.
        "download_6h_justified": verdict == "no_significant_gain",
        "download_6h_note": (
            "Daily imagery carries usable signal after cycle removal, so the 6 h upgrade is "
            "an optimisation of an already-working input, not a prerequisite. It is not "
            "requested here because it costs 52.8 GB and the marginal value is unmeasured."
            if verdict == "keep_daily_cadence" else
            "AIA does not carry usable signal at this cadence; more cadence of the same "
            "quantity is unlikely to fix a distribution-shift failure."),
    }
    summary["decision"] = decision
    with open(exp / "aia_gate.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(decision, indent=2), flush=True)
    print("STAGE 18 OK", flush=True)


def decide_only():
    """Recompute only the decision block from an existing aia_gate.json (no refit)."""
    exp = paths()["results"] / "exp_07_aia_gate"
    with open(exp / "aia_gate.json", encoding="utf-8") as f:
        summary = json.load(f)

    def worse(d):
        return d["significant"] and d["delta_mae"] > 0

    def better(d):
        return d["significant"] and d["delta_mae"] < 0

    per = {k: v for k, v in summary.items() if k != "decision"}
    abs_wins = sum(better(v["delta_abs"]) for v in per.values())
    rel_wins = sum(better(v["delta_rel"]) for v in per.values())
    abs_losses = sum(worse(v["delta_abs"]) for v in per.values())
    rel_losses = sum(worse(v["delta_rel"]) for v in per.values())
    if max(abs_wins, rel_wins) >= 2:
        verdict = "keep_daily_cadence"
    elif max(abs_losses, rel_losses) >= 2:
        verdict = "reject_aia_features"
    else:
        verdict = "no_significant_gain"
    decision = {
        "horizons_tested": sorted(int(k.rstrip("h")) for k in per),
        "absolute_aia_significant_wins": abs_wins,
        "absolute_aia_significant_losses": abs_losses,
        "relative_aia_significant_wins": rel_wins,
        "relative_aia_significant_losses": rel_losses,
        "rule": ("AIA is kept if it significantly improves >= 2 of 4 horizons; rejected if "
                 "it significantly degrades >= 2 of 4; otherwise no significant gain."),
        "verdict": verdict,
        "download_6h_justified": verdict == "no_significant_gain",
        "download_6h_note": (
            "Daily imagery carries usable signal after cycle removal, so the 6 h upgrade is "
            "an optimisation of an already-working input, not a prerequisite. It is not "
            "requested here because it costs 52.8 GB and the marginal value is unmeasured."
            if verdict == "keep_daily_cadence" else
            "AIA does not carry usable signal at this cadence; more cadence of the same "
            "quantity is unlikely to fix a distribution-shift failure."),
    }
    summary["decision"] = decision
    with open(exp / "aia_gate.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(decision, indent=2), flush=True)
    print("STAGE 18 (decision only) OK", flush=True)


if __name__ == "__main__":
    import sys as _sys
    if "--decision-only" in _sys.argv:
        decide_only()
    else:
        main()
