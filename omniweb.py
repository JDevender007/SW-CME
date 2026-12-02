from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
for d in ("data/processed", "models", "results/metrics",
          "results/predictions", "results/logs"):
    (ROOT / d).mkdir(parents=True, exist_ok=True)

CFG = {
    "seed": 42,
    "horizons": [1, 3, 6],
    "persistence_level": 0.90,
    "models": {
        "random_forest": {"n_estimators": 200, "random_state": 42, "n_jobs": -1},
        "xgboost": {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6,
                        "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42,
                        "n_jobs": -1, "tree_method": "hist"},
        "lightgbm": {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31,
                         "random_state": 42, "n_jobs": -1, "verbosity": -1},
    },
    "targets": ["target_speed_1h", "target_speed_3h", "target_speed_6h"],
    "timestamp": "timestamp_utc",
}

OMNI_LAG_DIR = None
_cfg_yaml = ROOT / "config" / "paths.yaml"
if _cfg_yaml.exists():
    try:
        import yaml
        _y = yaml.safe_load(_cfg_yaml.read_text()) or {}
        CFG["seed"] = _y.get("run", {}).get("seed", CFG["seed"])
        CFG["horizons"] = _y.get("run", {}).get("horizons", CFG["horizons"])
        CFG["persistence_level"] = _y.get("run", {}).get(
            "persistence_level", CFG["persistence_level"])
        for _m, _p in (_y.get("models") or {}).items():
            if _m in CFG["models"]:
                CFG["models"][_m].update(_p)
        _legacy = ROOT / (_y.get("roots") or {}).get("legacy", ".")
        _rel = (_y.get("paths") or {}).get("omni_lag_dir", "data/processed")
        _cand = _legacy / _rel
        if (_cand / "omni_train_lag.csv").exists():
            OMNI_LAG_DIR = _cand
    except Exception as e:
        print(f"[config] yaml fallback ({e}); using defaults")

if OMNI_LAG_DIR is None:
    for _cand in (ROOT / "data" / "processed",
                  ROOT.parent / "data" / "processed"):
        if (_cand / "omni_train_lag.csv").exists():
            OMNI_LAG_DIR = _cand
            break
if OMNI_LAG_DIR is None:
    raise FileNotFoundError(
        "omni_train_lag.csv not found - set paths.omni_lag_dir "
        "in config/paths.yaml or place the CSVs in data/processed")

TARGETS = CFG["targets"]
TS = CFG["timestamp"]
SEED = CFG["seed"]
np.random.seed(SEED)

P = {
    "omni_lag_dir": OMNI_LAG_DIR,
    "processed": ROOT / "data" / "processed",
    "models": ROOT / "models",
    "metrics": ROOT / "results" / "metrics",
    "predictions": ROOT / "results" / "predictions",
    "logs": ROOT / "results" / "logs",
}

FEATURE_COLS: list[str] = []


def drop_mangled_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    import re
    seen, dropped = set(), []
    for c in df.columns:
        base = re.sub(r"\.\d+$", "", c)
        if (base in seen and base != c) or c in seen:
            dropped.append(c)
            continue
        seen.add(c)
        seen.add(base)
    if dropped:
        df = df.drop(columns=dropped)
        print(f"[stage01] MAJ-3: removed duplicate column(s) {dropped}")
    return df


def load_splits() -> dict:
    global FEATURE_COLS
    out = {}
    for name in ("train", "val", "test"):
        df = pd.read_csv(P["omni_lag_dir"] / f"omni_{name}_lag.csv")
        df = drop_mangled_duplicates(df)
        df[TS] = pd.to_datetime(df[TS])
        out[name] = {"df": df, "start": df[TS].min(), "end": df[TS].max()}
    feats = [c for c in out["train"]["df"].columns
             if c not in TARGETS + [TS]]
    assert out["train"]["end"] < out["val"]["start"], "train/val overlap"
    assert out["val"]["end"] < out["test"]["start"], "val/test overlap"
    assert not (set(feats) & set(TARGETS)), "target leaked into features"
    FEATURE_COLS = feats
    return out


def xy(df: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.Series]:
    ycol = f"target_speed_{horizon}h"
    if ycol not in df.columns:
        raise KeyError(ycol)
    sub = df.dropna(subset=[ycol])
    return sub[FEATURE_COLS], sub[ycol]


def compute_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[m], y_pred[m]
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "n": int(m.sum()),
        "MAE": float(np.mean(np.abs(y_true - y_pred))),
        "RMSE": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "R2": float(1.0 - ss_res / ss_tot) if ss_tot else float("nan"),
        "Bias": float(np.mean(y_pred - y_true)),
    }


def save_predictions(df: pd.DataFrame, y_true, y_pred, path: Path,
                     timestamp=None) -> None:
    ts = df[TS].to_numpy() if timestamp is None else np.asarray(timestamp)
    pd.DataFrame({"timestamp": ts,
                  "y_true": np.asarray(y_true, dtype=float),
                  "y_pred": np.asarray(y_pred, dtype=float)}
                 ).to_parquet(path, index=False)


def stage01() -> None:
    print("=" * 60, flush=True)
    print("STAGE 01 - load, validate, clean OMNI lag splits", flush=True)
    print("=" * 60, flush=True)
    splits = load_splits()
    report = {"inputs": str(P["omni_lag_dir"]), "splits": {},
              "issues_fixed": [], "target_distinctness": {}}
    for name in ("train", "val", "test"):
        df = splits[name]["df"]
        df.to_parquet(P["processed"] / f"omni_lag_clean_{name}.parquet",
                      index=False)
        report["splits"][name] = {
            "rows": len(df), "cols": len(df.columns),
            "start": str(df[TS].min()), "end": str(df[TS].max()),
            "target_nonnull": {t: int(df[t].notna().sum()) for t in TARGETS},
            "dup_timestamps": int(df[TS].duplicated().sum()),
        }
        print(f"  {name:5s} {len(df):6d} rows  "
              f"{report['splits'][name]['start']} -> {report['splits'][name]['end']}")
    raw = pd.read_csv(P["omni_lag_dir"] / "omni_train_lag.csv",
                      nrows=0).columns
    dups = [c for i, c in enumerate(raw) if c in raw[:i]]
    if dups:
        report["issues_fixed"].append(f"duplicate CSV header(s) {dups} removed")
    tr = splits["train"]["df"]
    report["target_distinctness"] = {
        "frac_equal_1h_3h": float(np.mean(tr["target_speed_1h"].to_numpy()
                                          == tr["target_speed_3h"].to_numpy())),
        "frac_equal_1h_6h": float(np.mean(tr["target_speed_1h"].to_numpy()
                                          == tr["target_speed_6h"].to_numpy())),
    }
    report["n_features"] = len(FEATURE_COLS)
    with open(P["logs"] / "all_stage01.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    ok = (report["target_distinctness"]["frac_equal_1h_3h"] < 1.0
          and report["target_distinctness"]["frac_equal_1h_6h"] < 1.0)
    print(f"  features={len(FEATURE_COLS)}  MAJ-3 dups={dups}  "
          f"targets distinct={ok}")
    print("STAGE 01 OK")


def make_model(name: str):
    cfg = CFG["models"][name]
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**cfg)
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(**cfg)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**cfg)
    raise ValueError(name)


def stage02() -> None:
    print("=" * 60, flush=True)
    print("STAGE 02 - tree models per horizon", flush=True)
    print("=" * 60, flush=True)
    splits = load_splits()
    for mname in ("random_forest", "xgboost", "lightgbm"):
        for h in CFG["horizons"]:
            t0 = time.time()
            model = make_model(mname)
            X_tr, y_tr = xy(splits["train"]["df"], h)
            X_va, y_va = xy(splits["val"]["df"], h)
            X_te, y_te = xy(splits["test"]["df"], h)
            model.fit(X_tr, y_tr)
            rec = {"model": mname, "horizon_h": h,
                   "target": f"target_speed_{h}h",
                   "n_features": X_tr.shape[1],
                   "train_seconds": round(time.time() - t0, 2),
                   "splits": {}}
            for sname, Xs, ys, df_s in (
                    ("train", X_tr, y_tr, splits["train"]["df"]),
                    ("val", X_va, y_va, splits["val"]["df"]),
                    ("test", X_te, y_te, splits["test"]["df"])):
                pred = model.predict(Xs)
                rec["splits"][sname] = compute_metrics(ys, pred)
                if sname in ("val", "test"):
                    save_predictions(df_s.loc[Xs.index], ys, pred,
                                     P["predictions"] /
                                     f"{mname}_{h}h_{sname}.parquet")
            import joblib
            joblib.dump(model, P["models"] / f"omni_{mname}_{h}h.joblib")
            with open(P["metrics"] / f"{mname}_{h}h_metrics.json", "w") as f:
                json.dump(rec, f, indent=2)
            t = rec["splits"]["test"]
            print(f"  {mname:14s} {h}h  test MAE={t['MAE']:.4f} "
                  f"RMSE={t['RMSE']:.4f} R2={t['R2']:.5f}  "
                  f"({rec['train_seconds']}s)", flush=True)
    print("STAGE 02 OK")


def stage_base() -> None:
    print("=" * 60, flush=True)
    print("BASELINE - persistence + ensemble", flush=True)
    print("=" * 60, flush=True)
    splits = load_splits()
    for h in CFG["horizons"]:
        rec = {"horizon_h": h, "definition": "y_pred(t) = flow_speed_kms(t)"}
        for sname in ("train", "val", "test"):
            df = splits[sname]["df"].dropna(
                subset=[f"target_speed_{h}h", "flow_speed_kms"])
            rec[sname] = compute_metrics(df[f"target_speed_{h}h"],
                                         df["flow_speed_kms"])
            if sname in ("val", "test"):
                save_predictions(df, df[f"target_speed_{h}h"],
                                 df["flow_speed_kms"],
                                 P["predictions"] /
                                 f"persistence_{h}h_{sname}.parquet")
        with open(P["metrics"] / f"persistence_{h}h_metrics.json", "w") as f:
            json.dump(rec, f, indent=2)
        print(f"  persistence {h}h  test MAE={rec['test']['MAE']:.4f} "
              f"R2={rec['test']['R2']:.5f}")
    for h in CFG["horizons"]:
        w = {}
        for m in ("random_forest", "xgboost"):
            with open(P["metrics"] / f"{m}_{h}h_metrics.json") as f:
                w[m] = json.load(f)["splits"]["val"]["MAE"]
        raw = {m: 1.0 / max(v, 1e-9) for m, v in w.items()}
        tot = sum(raw.values())
        weights = {m: v / tot for m, v in raw.items()}
        rec = {"horizon_h": h, "members": list(weights), "weights": weights,
               "val_member_mae": w}
        for sname in ("val", "test"):
            parts = {m: pd.read_parquet(
                P["predictions"] / f"{m}_{h}h_{sname}.parquet")
                for m in weights}
            y_true = parts["random_forest"]["y_true"].to_numpy()
            y_pred = sum(weights[m] * parts[m]["y_pred"].to_numpy()
                         for m in weights)
            rec[sname] = compute_metrics(y_true, y_pred)
            save_predictions(parts["random_forest"], y_true, y_pred,
                             P["predictions"] / f"ensemble_{h}h_{sname}.parquet",
                             timestamp=parts["random_forest"][
                                 "timestamp"].to_numpy())
        with open(P["metrics"] / f"persistence_{h}h_metrics.json") as f:
            pers = json.load(f)["test"]["MAE"]
        rec["skill_vs_persistence_test"] = 1.0 - rec["test"]["MAE"] / pers
        with open(P["metrics"] / f"ensemble_{h}h_metrics.json", "w") as f:
            json.dump(rec, f, indent=2)
        print(f"  ensemble  {h}h  test MAE={rec['test']['MAE']:.4f}  "
              f"weights={ {k: round(v, 3) for k, v in weights.items()} }  "
              f"skill={rec['skill_vs_persistence_test']:+.3f}")
    print("BASELINE OK")


LOOKBACK = {1: 12, 3: 24, 6: 48}


def _sequences(X: np.ndarray, y: np.ndarray, lookback: int):
    n = len(X) - lookback
    if n <= 0:
        return np.empty((0, lookback, X.shape[1])), np.empty(0)
    Xs = np.lib.stride_tricks.sliding_window_view(X, (lookback, X.shape[1]))[:n]
    Xs = Xs.reshape(n, lookback, X.shape[1])
    return np.ascontiguousarray(Xs), y[lookback:lookback + n]


def _build(name: str, lookback: int, n_feat: int):
    from torch import nn

    if name == "lstm":
        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.core = nn.LSTM(n_feat, 64, batch_first=True)
                self.head = nn.Linear(64, 1)
            def forward(self, x):
                o, _ = self.core(x)
                return self.head(o[:, -1, :]).squeeze(-1)
        return M()
    if name == "gru":
        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.core = nn.GRU(n_feat, 64, batch_first=True)
                self.head = nn.Linear(64, 1)
            def forward(self, x):
                o, _ = self.core(x)
                return self.head(o[:, -1, :]).squeeze(-1)
        return M()
    if name == "tcn":
        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.convs = nn.ModuleList([
                    nn.Conv1d(n_feat if i == 0 else 32, 32, 3,
                              dilation=2 ** i) for i in range(5)])
                self.bns = nn.ModuleList([nn.BatchNorm1d(32)
                                           for _ in range(5)])
                self.head = nn.Linear(32, 1)
            def forward(self, x):
                h = x.transpose(1, 2)
                for c, b in zip(self.convs, self.bns, strict=True):
                    d = c.dilation[0]
                    h = nn.functional.pad(h, (d, d))
                    h = nn.functional.relu(b(c(h)))
                return self.head(h.amax(dim=2)).squeeze(-1)
        return M()
    raise ValueError(name)


def _predict(model, X, device, batch=4096) -> np.ndarray:
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).float().to(device)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


def stage02b() -> None:
    print("=" * 60, flush=True)
    print("STAGE 02b - deep models (PyTorch)", flush=True)
    print("=" * 60, flush=True)
    import torch
    from sklearn.preprocessing import StandardScaler
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  framework=pytorch {torch.__version__} device={device}")
    splits = load_splits()
    for mname in ("lstm", "gru", "tcn"):
        for h in CFG["horizons"]:
            t0 = time.time()
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            lookback = LOOKBACK[h]
            X_tr, y_tr = xy(splits["train"]["df"], h)
            X_va, y_va = xy(splits["val"]["df"], h)
            X_te, y_te = xy(splits["test"]["df"], h)
            xs = StandardScaler().fit(X_tr)
            ys = StandardScaler().fit(y_tr.to_numpy().reshape(-1, 1))
            Xtr = xs.transform(X_tr)
            Xva = xs.transform(X_va)
            Xte = xs.transform(X_te)
            ytr = ys.transform(y_tr.to_numpy().reshape(-1, 1)).ravel()
            Xtr_s, ytr_s = _sequences(Xtr, ytr, lookback)
            Xva_s, _ = _sequences(Xva, ys.transform(
                y_va.to_numpy().reshape(-1, 1)).ravel(), lookback)
            Xte_s, _ = _sequences(Xte, ys.transform(
                y_te.to_numpy().reshape(-1, 1)).ravel(), lookback)
            yva_true = y_va.to_numpy()[lookback:lookback + len(Xva_s)]
            yte_true = y_te.to_numpy()[lookback:lookback + len(Xte_s)]

            model = _build(mname, lookback, Xtr.shape[1]).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            loss_fn = torch.nn.MSELoss()
            Xt = torch.from_numpy(Xtr_s).float()
            yt = torch.from_numpy(ytr_s).float()
            Xv = torch.from_numpy(Xva_s).float()
            yv = torch.from_numpy(
                ys.transform(y_va.to_numpy().reshape(-1, 1)).ravel()
                [lookback:lookback + len(Xva_s)]).float()

            rng = np.random.default_rng(SEED)
            best_val, best_state, patience = float("inf"), None, 8
            epochs_run = 0
            for epoch in range(40):
                epochs_run = epoch + 1
                model.train()
                order = rng.permutation(len(Xt))
                for i in range(0, len(order), 64):
                    idx = order[i:i + 64]
                    opt.zero_grad()
                    loss = loss_fn(model(Xt[idx].to(device)),
                                   yt[idx].to(device))
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    vl = float(loss_fn(model(Xv.to(device)), yv.to(device)))
                if vl < best_val - 1e-6:
                    best_val, patience = vl, 8
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
                else:
                    patience -= 1
                    if patience <= 0:
                        break
            if best_state is not None:
                model.load_state_dict(best_state)

            def inv(a, ys=ys):
                # ys is a per-horizon loop variable; bind it as a default so
                # the closure can never pick up a later horizon's scaler (B023).
                return ys.inverse_transform(
                    np.asarray(a).reshape(-1, 1)).ravel()

            rec = {"model": mname, "horizon_h": h, "lookback": lookback,
                   "target": f"target_speed_{h}h", "epochs_run": epochs_run,
                   "train_seconds": round(time.time() - t0, 1),
                   "framework": f"pytorch-{torch.__version__}",
                   "device": device, "splits": {}}
            for sname, Xs, y_true, df_s in (
                    ("train", Xtr_s, y_tr.to_numpy()[lookback:
                     lookback + len(Xtr_s)], splits["train"]["df"]),
                    ("val", Xva_s, yva_true, splits["val"]["df"]),
                    ("test", Xte_s, yte_true, splits["test"]["df"])):
                pred = inv(_predict(model, Xs, device))
                rec["splits"][sname] = compute_metrics(y_true, pred)
                if sname in ("val", "test"):
                    save_predictions(df_s, y_true, pred,
                                     P["predictions"] /
                                     f"{mname}_{h}h_{sname}.parquet",
                                     timestamp=df_s[TS].to_numpy()[
                                         lookback:lookback + len(pred)])
            torch.save({"model_state": model.state_dict(), "model_name": mname,
                        "lookback": lookback, "n_features": int(Xtr.shape[1]),
                        "feature_cols": FEATURE_COLS,
                        "x_mean": xs.mean_, "x_scale": xs.scale_,
                        "y_mean": ys.mean_, "y_scale": ys.scale_,
                        "framework": f"pytorch-{torch.__version__}"},
                       P["models"] / f"omni_{mname}_{h}h.pt")
            with open(P["metrics"] / f"{mname}_{h}h_metrics.json", "w") as f:
                json.dump(rec, f, indent=2)
            t = rec["splits"]["test"]
            print(f"  {mname:5s} {h}h  test MAE={t['MAE']:.4f} "
                  f"RMSE={t['RMSE']:.4f} R2={t['R2']:.5f}  "
                  f"epochs={epochs_run} ({rec['train_seconds']}s)", flush=True)
            del model, Xt, yt, Xv, yv
            if device == "cuda":
                torch.cuda.empty_cache()
    print("STAGE 02b OK")


def stage03() -> None:
    print("=" * 60, flush=True)
    print("STAGE 03 - verification", flush=True)
    print("=" * 60, flush=True)
    checks, failures = [], []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            failures.append(name)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")

    splits = load_splits()
    n_re = 0
    for mj in sorted(P["metrics"].glob("*_metrics.json")):
        tag = mj.stem.replace("_metrics", "")
        pf = P["predictions"] / f"{tag}_test.parquet"
        if not pf.exists():
            continue
        rec = json.loads(mj.read_text())
        stored = rec.get("test") or (rec.get("splits") or {}).get("test")
        if not stored or "MAE" not in stored:
            continue
        p = pd.read_parquet(pf)
        got = compute_metrics(p["y_true"], p["y_pred"])
        ok = (abs(got["MAE"] - stored["MAE"]) < 1e-6
              and abs(got["R2"] - stored["R2"]) < 1e-6)
        check(f"recompute {tag}", ok,
              f"dMAE={abs(got['MAE']-stored['MAE']):.2e}")
        n_re += 1
    check("recomputed_at_least_15_tags", n_re >= 15, f"n={n_re}")
    maes = []
    for h in CFG["horizons"]:
        with open(P["metrics"] / f"random_forest_{h}h_metrics.json") as f:
            maes.append(json.load(f)["splits"]["test"]["MAE"])
    check("crit1_rf_horizons_distinct", len(set(maes)) == 3, f"maes={maes}")
    for pf in sorted(P["predictions"].glob("*_test.parquet")):
        p = pd.read_parquet(pf)
        pcols = [c for c in p.columns
                 if c == "y_pred" or c.startswith("y_pred_")]
        ok = ("y_true" in p.columns and pcols and len(p) > 0
              and p["y_true"].notna().all() and p[pcols].notna().all().all())
        check(f"pred_clean {pf.name}", bool(ok), f"n={len(p)}")
    check("chronological_splits",
          splits["train"]["end"] < splits["val"]["start"]
          and splits["val"]["end"] < splits["test"]["start"],
          f"train_end={splits['train']['end']} test_start={splits['test']['start']}")
    for h in CFG["horizons"]:
        with open(P["metrics"] / f"persistence_{h}h_metrics.json") as f:
            p = json.load(f)
        check(f"persistence_{h}h_defined", p["test"]["MAE"] > 0,
              f"MAE={p['test']['MAE']:.3f}")
    uc = P["metrics"] / "uncertainty_conformal.json"
    if uc.exists():
        for tag, r in json.loads(uc.read_text()).items():
            check(f"conformal_{tag}",
                  0.75 <= r["test_coverage"] <= 0.99,
                  f"coverage={r['test_coverage']:.3f}")
    report = {"n_checks": len(checks), "n_failed": len(failures),
              "failed": failures, "checks": checks}
    with open(P["logs"] / "all_verification.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"VERIFICATION: {len(checks)-len(failures)}/{len(checks)} passed")
    if failures:
        print("FAILED:", failures)
        sys.exit(1)
    print("STAGE 03 OK")


def stage07() -> None:
    print("=" * 60, flush=True)
    print("STAGE 07 - conformal uncertainty", flush=True)
    print("=" * 60, flush=True)
    alpha = 1.0 - CFG["persistence_level"]
    tags = []
    for m in ("random_forest", "xgboost", "lightgbm",
              "lstm", "gru", "tcn", "ensemble", "persistence"):
        for h in CFG["horizons"]:
            if ((P["predictions"] / f"{m}_{h}h_val.parquet").exists()
                    and (P["predictions"] / f"{m}_{h}h_test.parquet").exists()):
                tags.append(f"{m}_{h}h")
    out = {}
    for tag in tags:
        val = pd.read_parquet(P["predictions"] / f"{tag}_val.parquet")
        test = pd.read_parquet(P["predictions"] / f"{tag}_test.parquet")
        resid = np.abs(val["y_true"].to_numpy() - val["y_pred"].to_numpy())
        k = min(max(math.ceil((len(resid) + 1) * (1 - alpha)), 1), len(resid))
        q = float(np.sort(resid)[k - 1])
        rt = np.abs(test["y_true"].to_numpy() - test["y_pred"].to_numpy())
        out[tag] = {"model": tag, "nominal_coverage": 1 - alpha,
                    "n_val": int(len(resid)), "n_test": int(len(rt)),
                    "q_km_s": q, "test_coverage": float(np.mean(rt <= q)),
                    "test_mean_width_km_s": 2 * q,
                    "test_mae_km_s": float(np.mean(rt))}
    with open(P["metrics"] / "uncertainty_conformal.json", "w") as f:
        json.dump(out, f, indent=2)
    covs = [r["test_coverage"] for r in out.values()]
    print(f"  {len(out)} tags  coverage {min(covs):.3f}-{max(covs):.3f} "
          f"(nominal {1-alpha:.2f})  -> uncertainty_conformal.json")
    print("STAGE 07 OK")


def summary() -> None:
    print("\n" + "=" * 72)
    print("FINAL RESULTS (test set 2020+, MAE / RMSE km/s, R2)")
    print("=" * 72)
    print(f"{'model':16s} {'1h':>18s} {'3h':>18s} {'6h':>18s}")
    for m in ("random_forest", "xgboost", "lightgbm", "lstm", "gru", "tcn",
              "ensemble", "persistence"):
        cells = []
        for h in CFG["horizons"]:
            f = P["metrics"] / f"{m}_{h}h_metrics.json"
            if not f.exists():
                cells.append(f"{'-':>18s}")
                continue
            r = json.loads(f.read_text())
            t = r.get("test") or r.get("splits", {}).get("test")
            cells.append(f"{t['MAE']:7.3f}/{t['RMSE']:7.3f}/{t['R2']:6.3f}")
        print(f"{m:16s} " + " ".join(f"{c:>18s}" for c in cells))


def main() -> None:
    ap = argparse.ArgumentParser(description="OMNIWeb pipeline (single file)")
    ap.add_argument("--stage", choices=["01", "02", "02b", "base", "03", "07"],
                    help="run one stage only")
    ap.add_argument("--skip-deep", action="store_true",
                    help="skip LSTM/GRU/TCN training")
    args = ap.parse_args()

    if args.stage:
        {"01": stage01, "02": stage02, "02b": stage02b,
         "base": stage_base, "03": stage03, "07": stage07}[args.stage]()
        return

    t0 = time.time()
    stage01()
    stage02()
    if not args.skip_deep:
        stage02b()
    stage_base()
    stage03()
    stage07()
    summary()
    print(f"\nALL DONE in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
