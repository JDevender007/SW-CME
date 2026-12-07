"""Stage 32 - the pre-registered deep-model stage (DEC-040).

Executes DEC-040 exactly as written before any training code existed:

  grid A   len(deep.ARCHS) architectures x 20 tasks (4 params x 5 horizons),
           seed 42, base arm -- four under DEC-040, five after DEC-069 adds
           cnn_lstm (stage 45 re-runs this stage; cached fits are re-read)
  select   per task: smallest validation MAE (validation only, DEC-006)
  grid B   selected architecture re-fit at seeds 7 and 2024 (DEC-028 protocol)
  grid C   multimodal arm: len(deep.ARCHS) architectures x 5 Vsw horizons, seed 42
  select   per horizon: smallest validation MAE (multimodal arm)
  grid D   selected multimodal architecture at seeds 7/2024, plus the *same*
           (architecture, seed) base fits so the ablation is paired
  compare  deep vs stage-14 selected tree per task, and multimodal vs base per
           horizon: paired moving-block bootstrap (block 24 h, 500, seed 42) on
           common test rows, per seed; a claim needs the 95 % CI to exclude 0
           in the same direction at ALL three seeds (DEC-040(e))

Test data is evaluated once per finalised fit and never used for selection.
Every fit is resumable: its JSON + prediction parquets + weights are written on
completion and reloaded on re-run.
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
from vssc_sw.v2 import deep as D  # noqa: E402
from vssc_sw.v2 import eval as E  # noqa: E402
from vssc_sw.v2.aia import (  # noqa: E402
    add_relative_features,
    align_aia,
    paired_block_delta,  # noqa: E402
)
from vssc_sw.v2.dataset import HORIZONS_T1, PARAMS, build_all, load_omni  # noqa: E402

ROOT_REL = paths()["project_root"]


def rel(p: Path) -> str:
    return Path(p).relative_to(ROOT_REL).as_posix()


class Stage:
    def __init__(self, P):
        self.P = P
        self.exp = P["results"] / "exp_19_deep"
        self.fit_dir = self.exp / "fits"
        self.pred_dir = P["predictions"] / "v2" / "deep"
        self.model_dir = P["models"] / "v2" / "deep"
        for d in (self.exp, self.fit_dir, self.pred_dir, self.model_dir):
            d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ fit lifecycle
    def fit_path(self, arm, param, h, arch, seed) -> Path:
        return self.fit_dir / f"{arm}_{param}_{h}h_{arch}_seed{seed}.json"

    def ensure_fit(self, arm, param, h, arch, seed, tensors, frames) -> dict:
        fp = self.fit_path(arm, param, h, arch, seed)
        pv = self.pred_dir / f"{arm}_{param}_{h}h_{arch}_seed{seed}_val.parquet"
        pt = self.pred_dir / f"{arm}_{param}_{h}h_{arch}_seed{seed}_test.parquet"
        if fp.exists() and pv.exists() and pt.exists():
            with open(fp, encoding="utf-8") as f:
                r = json.load(f)
            # a fit written before the target scaler was persisted scored
            # standardized predictions against raw targets; never reuse it
            if "target_mean" in r and "target_std" in r:
                return r
            print(f"[32] discarding stale fit {fp.name} "
                  f"(no target scaler recorded)", flush=True)

        target = f"target_{param}_{h}h"
        sub = {}
        for split in ("train", "val", "test"):
            t = tensors[split]
            y = frames[split][target].to_numpy(dtype=float)[t["pos"]]
            keep = np.isfinite(y)
            sub[split] = {"X": t["X"][keep], "y": y[keep],
                          "ts": t["ts"][keep]}

        net, hist, secs = D.train_one(arch, sub["train"]["X"], sub["train"]["y"],
                                      sub["val"]["X"], sub["val"]["y"], seed)
        # train-only target scaler: the net predicts a z-score, and every metric
        # below is formed only after inverting it back to physical units.
        t_mean, t_std = float(hist["target_mean"]), float(hist["target_std"])
        res = {"arm": arm, "param": param, "horizon_h": h, "arch": arch,
               "seed": seed, "lookback": D.CONFIG["lookback"],
               "n_features": int(sub["train"]["X"].shape[2]),
               "n_train": int(len(sub["train"]["y"])),
               "n_val": int(len(sub["val"]["y"])),
               "n_test": int(len(sub["test"]["y"])),
               "target_mean": t_mean, "target_std": t_std,
               "epochs": hist["epochs"], "device": hist["device"],
               "train_seconds": round(secs, 2),
               "splits": {}}
        preds = {}
        for split in ("train", "val", "test"):
            if split == "train":
                continue            # train metrics are not a selection surface
            p = D.invert_target(D.predict(net, sub[split]["X"], hist["device"]),
                                t_mean, t_std)
            res["splits"][split] = E.metrics(sub[split]["y"], p)
            preds[split] = pd.DataFrame({
                "timestamp": pd.to_datetime(sub[split]["ts"]),
                "y_true": sub[split]["y"], "y_pred": p})
        res["val_mae"] = res["splits"]["val"]["MAE"]
        res["test_mae"] = res["splits"]["test"]["MAE"]

        preds["val"].to_parquet(pv, index=False)
        preds["test"].to_parquet(pt, index=False)
        meta = {"arm": arm, "param": param, "horizon_h": h, "arch": arch,
                "seed": seed,
                "decision": "DEC-069" if arch == "cnn_lstm" else "DEC-040"}
        D.save_fit(net, meta, self.model_dir / f"{tag(arm, param, h, arch, seed)}.pt")
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"[32] fit {tag(arm, param, h, arch, seed)}: "
              f"val MAE {res['val_mae']:.4f}  test MAE {res['test_mae']:.4f}  "
              f"{hist['epochs']} epochs  {secs:.0f}s  ({hist['device']})",
              flush=True)
        return res


def tag(arm, param, h, arch, seed) -> str:
    return f"{arm}_{param}_{h}h_{arch}_seed{seed}"


# --------------------------------------------------------------------------------------
# comparisons (DEC-040(e))
# --------------------------------------------------------------------------------------

def _read_pred(path: Path) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    return d


def compare_deep_vs_tree(stage: Stage, sel: dict, frames) -> list[dict]:
    """Per task x seed: selected deep vs stage-14 selected tree, common rows."""
    sel_models = pd.read_csv(stage.P["results"] / "exp_03_trees"
                             / "selected_models.csv")
    rows = []
    for param in PARAMS:
        for h in HORIZONS_T1:
            key = f"{param}_{h}h"
            arch = sel[key]["arch"]
            tree = sel_models[(sel_models["param"] == param)
                              & (sel_models["horizon_h"] == h)
                              ]["selected_model"].iloc[0]
            tpath = (stage.P["predictions"] / "v2"
                     / f"{tree}_{param}_{h}h_test.parquet")
            t = _read_pred(tpath)
            persist = (frames["test"][["timestamp_utc", param]]
                       .rename(columns={param: "persist"})
                       .assign(timestamp_utc=lambda d: pd.to_datetime(
                           d["timestamp_utc"], utc=True)))
            for seed in D.SEEDS:
                dp = _read_pred(stage.pred_dir /
                                f"base_{param}_{h}h_{arch}_seed{seed}_test.parquet")
                m = (dp.merge(t, on="timestamp", suffixes=("_deep", "_tree"))
                       .merge(persist, left_on="timestamp",
                              right_on="timestamp_utc", how="inner"))
                if m.empty:
                    raise RuntimeError(f"no common test rows for {key}")
                y = m["y_true_deep"].to_numpy(dtype=float)
                p_deep = m["y_pred_deep"].to_numpy(dtype=float)
                p_tree = m["y_pred_tree"].to_numpy(dtype=float)
                # delta = MAE(deep) - MAE(tree): negative favours deep
                d = paired_block_delta(y, p_tree, p_deep)
                p0 = m["persist"].to_numpy(dtype=float)
                rows.append({
                    "comparison": "deep_vs_tree", "param": param,
                    "horizon_h": h, "arch": arch, "tree_model": tree,
                    "seed": seed, "n_test": d["n"],
                    "mae_deep": float(np.mean(np.abs(y - p_deep))),
                    "mae_tree": float(np.mean(np.abs(y - p_tree))),
                    "mae_persistence": float(np.mean(np.abs(y - p0))),
                    "skill_vs_persistence":
                        E.skill_score(y, p_deep, p0),
                    "delta_mae": d["delta_mae"], "ci_low": d["ci_low"],
                    "ci_high": d["ci_high"],
                    "significant": d["significant"],
                })
    return rows


def compare_multimodal_vs_base(stage: Stage, mm_sel: dict) -> list[dict]:
    """Per Vsw horizon x seed: multimodal vs base at the same (arch, seed)."""
    rows = []
    for h in HORIZONS_T1:
        arch = mm_sel[f"{h}h"]["arch"]
        for seed in D.SEEDS:
            mp = _read_pred(stage.pred_dir /
                            f"mm_flow_speed_kms_{h}h_{arch}_seed{seed}_test.parquet")
            bp = _read_pred(stage.pred_dir /
                            f"base_flow_speed_kms_{h}h_{arch}_seed{seed}_test.parquet")
            m = mp.merge(bp, on="timestamp", suffixes=("_mm", "_base"))
            y = m["y_true_mm"].to_numpy(dtype=float)
            p_mm = m["y_pred_mm"].to_numpy(dtype=float)
            p_base = m["y_pred_base"].to_numpy(dtype=float)
            # delta = MAE(mm) - MAE(base): negative favours multimodal
            d = paired_block_delta(y, p_base, p_mm)
            rows.append({
                "comparison": "multimodal_vs_base", "param": "flow_speed_kms",
                "horizon_h": h, "arch": arch, "seed": seed,
                "n_test": d["n"],
                "mae_deep": float(np.mean(np.abs(y - p_mm))),
                "mae_tree": float(np.mean(np.abs(y - p_base))),
                "mae_persistence": float("nan"),
                "skill_vs_persistence": float("nan"),
                "delta_mae": d["delta_mae"], "ci_low": d["ci_low"],
                "ci_high": d["ci_high"],
                "significant": d["significant"],
            })
    return rows


def claim_rule(rows: list[dict]) -> str:
    """DEC-040(e): favourable CI excluding 0 at all three seeds, else no claim.

    The gate is only evaluated on a complete seed set: ``all(...)`` over an
    empty or truncated list is vacuously True, which would award a win to a
    comparison that lost a seed.
    """
    if sorted(int(r["seed"]) for r in rows) != sorted(D.SEEDS):
        return "incomplete_seeds"
    if all(r["ci_high"] < 0 for r in rows):
        return "deep_better"
    if all(r["ci_low"] > 0 for r in rows):
        return "reference_better"
    return "not_significant"


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------

def main() -> int:
    P = paths()
    st = Stage(P)
    print("=" * 70, flush=True)
    print("STAGE 32 - deep sequence models (DEC-040)", flush=True)
    print("=" * 70, flush=True)

    # ---------------------------------------------------------------- inputs
    ds = build_all(save=False, verbose=False)
    frames = ds["splits"]
    core_cols = list(ds["feature_cols"])
    print("[32] splits: " + ", ".join(f"{k}={len(v):,}"
                                       for k, v in frames.items()), flush=True)

    omni = load_omni()
    aia = pd.read_parquet(P["processed"] / "aia_features.parquet")
    aligned = align_aia(omni, add_relative_features(aia))
    rel_cols = [c for c in aligned.columns
                if c.startswith(("c193_", "c211_")) and c.endswith("_rel")]
    print(f"[32] multimodal arm: {len(core_cols)} core + {len(rel_cols)} "
          f"cycle-removed AIA features", flush=True)

    arms = {}
    for arm, cols in (("base", core_cols),
                      ("mm", core_cols + rel_cols)):
        f = {s: (frames[s].merge(aligned, on="timestamp_utc", how="left")
                 if arm == "mm" else frames[s])
             for s in frames}
        arms[arm] = {"cols": cols, "frames": f,
                     "tensors": D.assemble_arm(f, cols)}
        n = {s: len(arms[arm]["tensors"][s]["ts"]) for s in f}
        print(f"[32] arm {arm}: windows " + ", ".join(
            f"{k}={v:,}" for k, v in n.items()), flush=True)

    # ---------------------------------------------------------------- grid A
    print(f"[32] grid A: base arm, {len(D.ARCHS)} archs x {len(PARAMS) * len(HORIZONS_T1)} "
          "tasks, seed 42", flush=True)
    fits = {}
    for param in PARAMS:
        for h in HORIZONS_T1:
            for arch in D.ARCHS:
                fits[(param, h, arch, 42)] = st.ensure_fit(
                    "base", param, h, arch, 42,
                    arms["base"]["tensors"], arms["base"]["frames"])

    # ---------------------------------------------------------------- selection (base)
    sel = {}
    for param in PARAMS:
        for h in HORIZONS_T1:
            cand = {a: fits[(param, h, a, 42)]["val_mae"] for a in D.ARCHS}
            best = min(cand, key=cand.get)
            sel[f"{param}_{h}h"] = {"arch": best, "val_mae": cand[best],
                                    "all": cand}
            print(f"[32] select {param} +{h}h -> {best} "
                  f"(val MAE {cand[best]:.4f})", flush=True)

    # ---------------------------------------------------------------- grid B
    print("[32] grid B: base selected arch, seeds 7/2024", flush=True)
    for key, s in sel.items():
        param, hh = key.rsplit("_", 1)
        h = int(hh[:-1])
        for seed in (7, 2024):
            fits[(param, h, s["arch"], seed)] = st.ensure_fit(
                "base", param, h, s["arch"], seed,
                arms["base"]["tensors"], arms["base"]["frames"])

    # ---------------------------------------------------------------- grid C
    print(f"[32] grid C: multimodal arm, {len(D.ARCHS)} archs x {len(HORIZONS_T1)} "
          "Vsw horizons, seed 42", flush=True)
    v = "flow_speed_kms"
    for h in HORIZONS_T1:
        for arch in D.ARCHS:
            fits[(v, h, arch, 42, "mm")] = st.ensure_fit(
                "mm", v, h, arch, 42, arms["mm"]["tensors"], arms["mm"]["frames"])

    mm_sel = {}
    for h in HORIZONS_T1:
        cand = {a: fits[(v, h, a, 42, "mm")]["val_mae"] for a in D.ARCHS}
        best = min(cand, key=cand.get)
        mm_sel[f"{h}h"] = {"arch": best, "val_mae": cand[best], "all": cand}
        print(f"[32] select multimodal +{h}h -> {best} "
              f"(val MAE {cand[best]:.4f})", flush=True)

    # ---------------------------------------------------------------- grid D
    print("[32] grid D: multimodal seeds 7/2024 + paired base fits", flush=True)
    for h in HORIZONS_T1:
        arch = mm_sel[f"{h}h"]["arch"]
        for seed in (7, 2024):
            st.ensure_fit("mm", v, h, arch, seed,
                          arms["mm"]["tensors"], arms["mm"]["frames"])
            # the ablation needs base at the SAME (arch, seed): may differ from
            # the base-selected architecture, so ensure it explicitly
            st.ensure_fit("base", v, h, arch, seed,
                          arms["base"]["tensors"], arms["base"]["frames"])

    # ---------------------------------------------------------------- comparisons
    print("[32] comparisons: deep vs tree (20 tasks x 3 seeds)", flush=True)
    rows = compare_deep_vs_tree(st, sel, frames)
    print("[32] comparisons: multimodal vs base (5 horizons x 3 seeds)",
          flush=True)
    rows += compare_multimodal_vs_base(st, mm_sel)

    tab = pd.DataFrame(rows)
    tab.to_csv(st.exp / "deep_comparisons.csv", index=False)

    # per-fit result table (every fit of both arms, all seeds)
    fit_rows = []
    for fp in sorted(st.fit_dir.glob("*.json")):
        with open(fp, encoding="utf-8") as f:
            r = json.load(f)
        fit_rows.append({
            "arm": r["arm"], "param": r["param"], "horizon_h": r["horizon_h"],
            "arch": r["arch"], "seed": r["seed"], "n_train": r["n_train"],
            "n_val": r["n_val"], "n_test": r["n_test"],
            "epochs": r["epochs"], "train_seconds": r["train_seconds"],
            "val_MAE": r["splits"]["val"]["MAE"],
            "test_MAE": r["splits"]["test"]["MAE"],
            "test_RMSE": r["splits"]["test"]["RMSE"],
            "test_R2": r["splits"]["test"]["R2"],
        })
    pd.DataFrame(fit_rows).to_csv(st.exp / "deep_results.csv", index=False)

    # ---------------------------------------------------------------- summary
    def per_task_claim(param, h):
        sub = [r for r in rows if r["comparison"] == "deep_vs_tree"
               and r["param"] == param and r["horizon_h"] == h]
        c = claim_rule(sub)
        r42 = next(r for r in sub if r["seed"] == 42)
        return {"arch": r42["arch"], "tree_model": r42["tree_model"],
                "n_test": r42["n_test"],
                "mae_deep_seed42": r42["mae_deep"],
                "mae_tree": r42["mae_tree"],
                "skill_vs_persistence": r42["skill_vs_persistence"],
                "delta_by_seed": {str(r["seed"]): [r["delta_mae"],
                                                   r["ci_low"], r["ci_high"]]
                                  for r in sub},
                "claim": "deep_beats_tree" if c == "deep_better"
                         else ("tree_beats_deep" if c == "reference_better"
                               else "incomplete_seeds"
                               if c == "incomplete_seeds"
                               else "no_significant_difference")}

    def per_hz_claim(h):
        sub = [r for r in rows if r["comparison"] == "multimodal_vs_base"
               and r["horizon_h"] == h]
        c = claim_rule(sub)
        r42 = next(r for r in sub if r["seed"] == 42)
        return {"arch": r42["arch"], "n_test": r42["n_test"],
                "mae_mm_seed42": r42["mae_deep"],
                "mae_base": r42["mae_tree"],
                "delta_by_seed": {str(r["seed"]): [r["delta_mae"],
                                                   r["ci_low"], r["ci_high"]]
                                  for r in sub},
                "claim": "multimodal_better" if c == "deep_better"
                         else ("base_better" if c == "reference_better"
                               else "incomplete_seeds"
                               if c == "incomplete_seeds"
                               else "no_significant_difference")}

    summary = {
        "design": {
            "decision": "DEC-040",
            "decisions": ["DEC-040"] + (["DEC-069"] if "cnn_lstm" in D.ARCHS
                                        else []),
            "config": {k: (list(v) if isinstance(v, tuple) else v)
                       for k, v in D.CONFIG.items()},
            "architectures": list(D.ARCHS),
            "seeds": list(D.SEEDS),
            "arms": {"base": len(core_cols),
                     "multimodal": len(core_cols) + len(rel_cols)},
            "selection": "validation MAE only; test evaluated once per fit",
            "significance": "paired moving-block bootstrap, block 24 h, "
                            "500 resamples, seed 42; claim requires the 95 % CI "
                            "to exclude 0 in the same direction at all seeds",
        },
        "counts": {
            "fits": len(list(st.fit_dir.glob('*.json'))),
            "tasks": len(PARAMS) * len(HORIZONS_T1),
            "n_train_windows": {s: int(len(arms["base"]["tensors"][s]["ts"]))
                                for s in ("train", "val", "test")},
        },
        "selections": sel,
        "multimodal_selections": mm_sel,
        "deep_vs_tree": {f"{p}_{h}h": per_task_claim(p, h)
                         for p in PARAMS for h in HORIZONS_T1},
        "multimodal_ablation": {f"{h}h": per_hz_claim(h)
                                for h in HORIZONS_T1},
        "artefacts": {"results_csv": rel(st.exp / "deep_results.csv"),
                      "comparisons_csv": rel(st.exp / "deep_comparisons.csv"),
                      "predictions": rel(st.pred_dir),
                      "weights": rel(st.model_dir)},
    }
    claims = [v["claim"] for v in summary["deep_vs_tree"].values()]
    summary["counts"]["deep_beats_tree"] = claims.count("deep_beats_tree")
    mm_claims = [v["claim"] for v in summary["multimodal_ablation"].values()]
    summary["counts"]["multimodal_better"] = mm_claims.count("multimodal_better")
    with open(st.exp / "deep_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[32] deep beats tree in {summary['counts']['deep_beats_tree']}/20 "
          f"tasks; multimodal better in "
          f"{summary['counts']['multimodal_better']}/5 horizons", flush=True)
    print(f"[32] wrote {st.exp}", flush=True)
    print("STAGE 32 OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
