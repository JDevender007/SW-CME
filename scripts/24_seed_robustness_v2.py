"""Stage 24 — seed robustness of the 20 validation-selected models.

Every selected model in stage 14 was fitted once, at seed 42. The AIA gate (stage 18b)
was already re-tested over three seeds before its headline was reported (DEC-025); this
stage applies the same discipline to the regression headline.

The released seed-42 predictions are read from disk (not refitted), and the selected
family/target form is refitted at seeds 7 and 2024 on the identical rows. Reported per
task: test MAE for each seed, the spread, and whether the sign of skill versus
persistence changes. Persistence is recomputed on the same rows so the comparison is
exact.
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
from vssc_sw.v2.dataset import build_all  # noqa: E402

SEEDS = (7, 2024)
BASELINE_SEED = 42


def split_label(model_label: str) -> tuple[str, bool]:
    """``lightgbm_res`` -> (``lightgbm``, True); ``random_forest`` -> (``random_forest``, False)."""
    if model_label.endswith("_res"):
        return model_label[:-4], True
    return model_label, False


def main():
    P = paths()
    exp = P["results"] / "exp_12_seed_robustness"
    exp.mkdir(parents=True, exist_ok=True)
    pred_released = P["predictions"] / "v2"
    print("=" * 70, flush=True)
    print("STAGE 24 — seed robustness of the selected models", flush=True)
    print("=" * 70, flush=True)

    sel = pd.read_csv(P["results"] / "exp_03_trees" / "selected_models.csv")
    ds = build_all(horizons=[1, 3, 6, 12, 24], save=False, verbose=False)
    cols = ds["feature_cols"]

    out = {"seeds": [BASELINE_SEED, *SEEDS], "tasks": {}}
    rows = []
    for _, r in sel.iterrows():
        p, h, label = r["param"], int(r["horizon_h"]), r["selected_model"]
        family, residual = split_label(label)

        fp = pred_released / f"{label}_{p}_{h}h_test.parquet"
        if not fp.exists():
            print(f"[seed] missing released predictions for {label} {p} {h}h", flush=True)
            continue
        released = pd.read_parquet(fp)
        ts = pd.DatetimeIndex(released["timestamp"])
        y_all = released["y_true"].to_numpy(dtype=float)
        p_all = released["y_pred"].to_numpy(dtype=float)

        # One row set for every seed. Persistence is undefined where the L1 base value is
        # missing, so those rows are excluded everywhere instead of producing a NaN skill
        # for some tasks and not others.
        base_all = ds["splits"]["test"].set_index("timestamp_utc")[p].reindex(ts)
        base_all = base_all.to_numpy(dtype=float)
        scored = np.isfinite(base_all) & np.isfinite(y_all) & np.isfinite(p_all)
        y, base = y_all[scored], base_all[scored]
        pers_mae = float(np.mean(np.abs(y - base)))

        per_seed = {BASELINE_SEED: {
            "mae": float(np.mean(np.abs(y - p_all[scored]))),
            "n": int(scored.sum()),
            "source": "released stage-14 artefact",
        }}
        for seed in SEEDS:
            from vssc_sw.v2.models import _slice_xy, make_model
            target = f"target_{p}_{h}h"
            Xtr, ytr, _ = _slice_xy(ds["splits"]["train"], cols, target)
            Xte, yte_te, _ = _slice_xy(ds["splits"]["test"], cols, target)
            btr = ds["splits"]["train"].loc[Xtr.index, p].to_numpy(dtype=float)
            bte = ds["splits"]["test"].loc[Xte.index, p].to_numpy(dtype=float)
            keep_tr = np.isfinite(btr)
            Xtr, ytr, btr = Xtr[keep_tr], ytr[keep_tr], btr[keep_tr]
            ytr_fit = ytr - btr if residual else ytr
            model = make_model(family, seed=seed)
            model.fit(Xtr, ytr_fit)
            pred = model.predict(Xte)
            if residual:
                pred = pred + bte

            # score on the same timestamps as the released arm
            te_ts = pd.DatetimeIndex(ds["splits"]["test"].loc[Xte.index, "timestamp_utc"])
            pos = pd.Series(np.arange(len(te_ts)), index=te_ts).reindex(ts[scored])
            ok = pos.notna().to_numpy()
            idx = pos.dropna().to_numpy().astype(int)
            per_seed[seed] = {
                "mae": float(np.mean(np.abs(y[ok] - pred[idx]))),
                "n": int(ok.sum()),
                "source": "refit",
            }
            print(f"[seed] {p:20s} +{h:2d}h {label:15s} seed={seed:4d} "
                  f"MAE={per_seed[seed]['mae']:.4f}", flush=True)

        maes = {s: v["mae"] for s, v in per_seed.items()}
        skills = {s: (float(1 - m / pers_mae)
                      if np.isfinite(pers_mae) and pers_mae > 0 else float("nan"))
                  for s, m in maes.items()}
        signs = {s: bool(np.isfinite(sk) and sk > 0) for s, sk in skills.items()}
        rec = {
            "param": p, "horizon_h": h, "model_label": label, "family": family,
            "residual": residual, "persistence_mae": pers_mae,
            "mae_by_seed": maes, "skill_by_seed": skills,
            "skill_positive_all_seeds": bool(all(signs.values())),
            "mae_mean": float(np.mean(list(maes.values()))),
            "mae_min": float(np.min(list(maes.values()))),
            "mae_max": float(np.max(list(maes.values()))),
            "mae_spread": float(np.max(list(maes.values())) - np.min(list(maes.values()))),
            "n_test": int(len(y)),
            "row_counts_identical_across_seeds": bool(
                len({v["n"] for v in per_seed.values()}) == 1),
        }
        out["tasks"][f"{p}_{h}h"] = rec
        rows.append(rec)

    tab = pd.DataFrame(rows)
    tab.to_csv(exp / "seed_robustness.csv", index=False)
    summary = {
        "n_tasks": int(len(tab)),
        "all_seeds_positive_skill": int(tab["skill_positive_all_seeds"].sum()),
        "tasks_on_identical_rows": int(tab["row_counts_identical_across_seeds"].sum()),
        "max_spread_kmh": float(tab.loc[tab["param"] == "flow_speed_kms", "mae_spread"].max()),
        "rows_note": "all three seeds are scored on the rows where the L1 base value is "
                     "finite, so the seed-42 MAE here can differ marginally from the "
                     "stage-14 value, which used every released row",
        "seeds": [BASELINE_SEED, *SEEDS],
    }
    out["summary"] = summary
    with open(exp / "seed_robustness.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=float)
    print(json.dumps(summary, indent=2), flush=True)
    print("STAGE 24 OK", flush=True)


if __name__ == "__main__":
    main()
