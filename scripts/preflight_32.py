"""Dry pre-flight of stage 32's comparison path -- reads real inputs, writes nothing.

Checks the pieces compare_deep_vs_tree / compare_multimodal_vs_base need, so a
missing column or signature drift fails in 10 seconds instead of after 140 fits.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

from vssc_sw.config import paths
from vssc_sw.v2 import deep as D
from vssc_sw.v2 import eval as E
from vssc_sw.v2.aia import paired_block_delta
from vssc_sw.v2.dataset import HORIZONS_T1, PARAMS, build_all

P = paths()
ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"[{'OK ' if cond else 'BAD'}] {name} {detail}")


# 0. the deep module must import and expose the COR-08 scaler inversion -------
check("deep module imports and exposes invert_target",
      callable(getattr(D, "invert_target", None)))


# 1. selected-model table -------------------------------------------------------
sel = pd.read_csv(P["results"] / "exp_03_trees" / "selected_models.csv")
check("selected_models columns",
      {"param", "horizon_h", "selected_model"} <= set(sel.columns),
      sorted(sel.columns))
check("selected_models rows", len(sel) == 20, f"n={len(sel)}")

# 2. tree predictions exist for every task ---------------------------------------
missing = []
for param in PARAMS:
    for h in HORIZONS_T1:
        row = sel[(sel["param"] == param) & (sel["horizon_h"] == h)]
        if row.empty:
            missing.append(f"{param}+{h}h (no selection row)")
            continue
        tree = row["selected_model"].iloc[0]
        p = P["predictions"] / "v2" / f"{tree}_{param}_{h}h_test.parquet"
        if not p.exists():
            missing.append(f"{tree}_{param}_{h}h_test.parquet")
            continue
        d = pd.read_parquet(p)
        if not {"timestamp", "y_true", "y_pred"} <= set(d.columns):
            missing.append(f"{p.name} cols={sorted(d.columns)}")
check("tree prediction files + columns", not missing, missing[:5])

# 3. the merge shape used by compare_deep_vs_tree ------------------------------
tree = pd.read_parquet(P["predictions"] / "v2"
                       / f"{sel.iloc[0]['selected_model']}_{sel.iloc[0]['param']}"
                       f"_{int(sel.iloc[0]['horizon_h'])}h_test.parquet")
fake = tree[["timestamp"]].copy()
fake["y_pred"] = fake["y_true"] = np.asarray(tree["y_pred"]) * 1.01
fake["timestamp"] = pd.to_datetime(fake["timestamp"], utc=True)

ds = build_all(save=False, verbose=False)
frames = ds["splits"]
param = sel.iloc[0]["param"]
persist = (frames["test"][["timestamp_utc", param]].rename(
    columns={param: "persist"}).assign(
        timestamp_utc=lambda d: pd.to_datetime(d["timestamp_utc"], utc=True)))
m = (fake.merge(tree, on="timestamp", suffixes=("_deep", "_tree"))
       .merge(persist, left_on="timestamp", right_on="timestamp_utc",
              how="inner"))
check("merge yields rows", len(m) > 1000, f"n={len(m)}")
check("merge columns", {"y_true_deep", "y_pred_deep", "y_pred_tree",
                        "persist"} <= set(m.columns), sorted(m.columns))

y = m["y_true_deep"].to_numpy(float)
p_deep = m["y_pred_deep"].to_numpy(float)
p_tree = m["y_pred_tree"].to_numpy(float)
p0 = m["persist"].to_numpy(float)

d = paired_block_delta(y, p_tree, p_deep)
check("paired_block_delta", {"n", "delta_mae", "ci_low", "ci_high",
                             "significant"} <= set(d), sorted(d))
check("ci brackets delta",
      d["ci_low"] <= d["delta_mae"] <= d["ci_high"],
      f"{d['ci_low']:.4f} .. {d['delta_mae']:.4f} .. {d['ci_high']:.4f}")
sk = E.skill_score(y, p_deep, p0)
check("skill_score finite", np.isfinite(sk), f"{sk:.4f}")
m5 = paired_block_delta(y[:240], p_tree[:240], p_deep[:240])
check("small-sample block bootstrap does not crash", "delta_mae" in m5)

# 4. deep prediction files: the real one must be standardised-inverted ---------
sample = sorted((P["predictions"] / "v2" / "deep").glob("*_test.parquet"))
check("deep test predictions exist for resumed fits", len(sample) > 0,
      f"n={len(sample)}")
if sample:
    dd = pd.read_parquet(sample[0])
    check("deep prediction columns",
          {"timestamp", "y_true", "y_pred"} <= set(dd.columns),
          sorted(dd.columns))
    check("deep y_pred is in target units (not z-scores)",
          float(np.std(dd["y_pred"])) > 1.0
          or abs(float(np.mean(dd["y_pred"]))) > 1.0,
          f"mean={float(np.mean(dd['y_pred'])):.3f} "
          f"std={float(np.std(dd['y_pred'])):.3f}")

# 5. fit records now carry the scaler ------------------------------------------
fits = sorted((P["results"] / "exp_19_deep" / "fits").glob("*.json"))
bad = [f.name for f in fits
       if not {"target_mean", "target_std"} <= set(
           __import__("json").load(open(f, encoding="utf-8")))]
check("every fit record carries the scaler", not bad, bad[:3])

# 6. seed grid completeness so far ---------------------------------------------
check("grid A seed-42 fits accumulating", len(fits) >= 4, f"n={len(fits)}")

print(f"\n[{'PREFLIGHT OK' if ok else 'PREFLIGHT FAILED'}]")
sys.exit(0 if ok else 1)
