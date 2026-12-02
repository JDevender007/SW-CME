"""CME Tier-1 tasks: occurrence classification and parameter regression.

Occurrence
----------
Target: ``y(t, W) = 1`` if at least one CDAW CME has its first-appearance time in
``(t, t + W]``. Windows W = 6/12/24 h. Because the label looks forward by W hours,
the last W rows of train and val are purged (same embargo logic as the regressors).
Primary metric is PR-AUC with a reliability table and Brier score; accuracy is
reported for completeness only and is explicitly *not* used for model selection.

Parameter regression
--------------------
Targets: CME linear speed, angular width, and the position angle encoded as
``(sin PA, cos PA)``. Inputs are the pre-event L1 state (trailing 6 h window ending
at the CME first-appearance time) plus the previous day's AIA summary statistics.
There is no coronagraph imagery in this project, so this is an *attribution*
baseline, not an operational nowcast; that limitation is carried into every table.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import eval as E
from .dataset import load_omni

CME_COLS = ["flow_speed_kms", "proton_density_cm3", "b_field_mag_avg_nt", "bz_gsm_nt",
            "proton_temperature_k", "flow_pressure_npa", "plasma_beta"]
PRE_WINDOW_H = 6


# --------------------------------------------------------------------------------------
# Occurrence
# --------------------------------------------------------------------------------------

def load_cme_times(catalog_path, halo_only: bool = False) -> pd.Series:
    cat = pd.read_parquet(catalog_path)
    if halo_only:
        cat = cat[cat["is_halo"].astype(bool)]
    t = pd.to_datetime(cat["observation_time"], utc=True)
    return t.sort_values().reset_index(drop=True)


def build_occurrence_labels(omni: pd.DataFrame, cme_times: pd.Series, window_h: int) -> pd.Series:
    """1 if a CME first appears in (t, t+window_h]."""
    idx = pd.date_range(omni["timestamp_utc"].min().floor("h"),
                        omni["timestamp_utc"].max().ceil("h"), freq="h", tz="UTC")
    counts = (cme_times.dt.floor("h").value_counts()
              .reindex(idx, fill_value=0).astype(int))
    # forward-looking window: sum of counts in (t, t+W]
    fwd = counts[::-1].rolling(window_h, min_periods=1).sum()[::-1]
    fwd = fwd.shift(-1)  # exclude the current hour
    lab = (fwd > 0).astype(float)
    lab = lab.reindex(omni["timestamp_utc"]).to_numpy()
    return pd.Series(lab, index=pd.DatetimeIndex(omni["timestamp_utc"]),
                     name=f"cme_occur_{window_h}h")


def occurrence_features(df: pd.DataFrame, feature_cols) -> pd.DataFrame:
    return df[feature_cols]


def _fit_occurrence(name: str, Xtr, ytr, Xva, yva, Xte, yte, seed: int = 42):
    if name == "lightgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                               subsample=0.8, colsample_bytree=0.8, random_state=seed,
                               n_jobs=-1, verbosity=-1)
    elif name == "logistic":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        m = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                      ("m", LogisticRegression(max_iter=2000, random_state=seed))])
    else:
        raise ValueError(name)
    m.fit(Xtr, ytr)
    return m, m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]


def _fit_occurrence_cv(name: str, Xtr, ytr, n_splits: int = 3, seed: int = 42):
    """Chronological out-of-fold probabilities inside the training period.

    The validation block (2017-2019) is a deep solar minimum, so its event rate is an
    order of magnitude below the test period's. A calibrator fitted there cannot transfer.
    These out-of-fold training probabilities come from a period that brackets a solar
    maximum, so their base rate is representative; no validation or test label is used.
    """
    from sklearn.model_selection import TimeSeriesSplit
    oof = np.full(len(Xtr), np.nan)
    for tr_idx, te_idx in TimeSeriesSplit(n_splits=n_splits).split(Xtr):
        if len(np.unique(ytr.iloc[tr_idx])) < 2:
            continue
        m, _, _ = _fit_occurrence(name, Xtr.iloc[tr_idx], ytr.iloc[tr_idx],
                                  Xtr.iloc[te_idx], ytr.iloc[te_idx],
                                  Xtr.iloc[te_idx], ytr.iloc[te_idx], seed=seed)
        oof[te_idx] = m.predict_proba(Xtr.iloc[te_idx])[:, 1]
    return oof


def run_occurrence(ds: dict, catalog_path, out_dir, windows=(6, 12, 24),
                   label_kind: str = "any") -> dict:
    """``label_kind='any'`` counts every CDAW CME; ``'halo'`` counts only halo CMEs.

    Halo CMEs are the Earth-directed candidates, so the halo label is the physically
    meaningful task and is reported first. The ``any`` label has a very high base rate
    (a CME is catalogued somewhere on the limb several times a day) and is kept as a
    diagnostic that demonstrates why base-rate-dominated tasks cannot be scored with
    accuracy.
    """
    omni = load_omni()
    cme_times = load_cme_times(catalog_path, halo_only=(label_kind == "halo"))
    cols = ds["feature_cols"]
    out = {}
    for w in windows:
        lab_all = build_occurrence_labels(omni, cme_times, w)
        parts = {}
        for s in ("train", "val", "test"):
            df = ds["splits"][s].copy()
            ts = pd.to_datetime(df["timestamp_utc"])
            lab = lab_all.reindex(ts).to_numpy()
            # embargo: rows whose forward window leaves the split are unlabelled
            boundary = ts.max()
            inside = (ts + pd.Timedelta(w, unit="h") <= boundary) if s != "test" else np.ones(len(ts), bool)
            lab = np.where(inside, lab, np.nan)
            df["y"] = lab
            df = df.dropna(subset=["y"])
            parts[s] = df
        Xtr, ytr = parts["train"][cols], parts["train"]["y"].astype(int)
        Xva, yva = parts["val"][cols], parts["val"]["y"].astype(int)
        Xte, yte = parts["test"][cols], parts["test"]["y"].astype(int)

        base_rate = float(ytr.mean())
        records: dict[str, Any] = {}
        for mname in ("lightgbm", "logistic"):
            model, pva, pte = _fit_occurrence(mname, Xtr, ytr, Xva, yva, Xte, yte)
            # threshold chosen on validation by maximum F1
            from sklearn.metrics import precision_recall_curve
            prec, rec, thr = precision_recall_curve(yva, pva)
            denom = prec + rec
            f1 = np.divide(2 * prec * rec, denom, out=np.zeros_like(denom), where=denom > 0)
            best = float(thr[np.argmax(f1[:-1])]) if len(thr) else 0.5
            records[mname] = {
                "val": {"pr_auc": E.pr_auc(yva, pva), "roc_auc": E.roc_auc(yva, pva),
                        "brier": E.brier(yva, pva), "base_rate": float(yva.mean()),
                        **E.threshold_report(yva, pva, best)},
                "test": {"pr_auc": E.pr_auc(yte, pte), "roc_auc": E.roc_auc(yte, pte),
                         "brier": E.brier(yte, pte), "base_rate": float(yte.mean()),
                         **E.threshold_report(yte, pte, best)},
                # Hourly labels are strongly autocorrelated, so the interval is a moving-block
                # bootstrap (24 h blocks), matching the regression CIs in stage 14.
                "test_ci": {
                    "pr_auc": E.block_bootstrap_ci_generic(yte.to_numpy(), pte, E.pr_auc),
                    "roc_auc": E.block_bootstrap_ci_generic(yte.to_numpy(), pte, E.roc_auc),
                },
                "threshold": best,
                "reliability_test": E.reliability(yte.to_numpy(), pte),
                "n_train": int(len(Xtr)), "n_val": int(len(Xva)), "n_test": int(len(Xte)),
            }
            pd.DataFrame({"timestamp": parts["test"]["timestamp_utc"].to_numpy(),
                          "y_true": yte.to_numpy(), "y_pred": pte}
                         ).to_parquet(out_dir / f"occur_{label_kind}_{mname}_{w}h_test.parquet",
                                      index=False)
            pd.DataFrame({"timestamp": parts["val"]["timestamp_utc"].to_numpy(),
                          "y_true": yva.to_numpy(), "y_pred": pva}
                         ).to_parquet(out_dir / f"occur_{label_kind}_{mname}_{w}h_val.parquet",
                                      index=False)
            oof = _fit_occurrence_cv(mname, Xtr, ytr)
            keep = np.isfinite(oof)
            pd.DataFrame({"timestamp": parts["train"]["timestamp_utc"].to_numpy()[keep],
                          "y_true": ytr.to_numpy()[keep], "y_pred": oof[keep]}
                         ).to_parquet(out_dir / f"occur_{label_kind}_{mname}_{w}h_oof.parquet",
                                      index=False)
            records[mname]["oof"] = {
                "pr_auc": E.pr_auc(ytr.to_numpy()[keep], oof[keep]),
                "base_rate": float(ytr.to_numpy()[keep].mean()),
                "n": int(keep.sum()),
            }

        # baseline: climatology (constant train base rate, carries no information)
        rec_clim = np.full(len(yte), base_rate)
        records["climatology"] = {
            "test": {"pr_auc": E.pr_auc(yte, rec_clim), "brier": E.brier(yte, rec_clim),
                     "base_rate": float(yte.mean())}}
        out[f"{w}h"] = {"label_kind": label_kind, "base_rate_train": base_rate,
                        "n_pos_train": int(ytr.sum()),
                        "models": records,
                        "n": {"train": int(len(Xtr)), "val": int(len(Xva)),
                              "test": int(len(Xte))}}
        print(f"[occurrence {label_kind:4s} {w:2d}h] base_rate={base_rate:.4f} "
              f"pos_train={int(ytr.sum()):,}  "
              + "  ".join(f"{m}: PR-AUC={r['test']['pr_auc']:.4f} Brier={r['test']['brier']:.4f}"
                          for m, r in records.items() if m != "climatology"), flush=True)
    return out


# --------------------------------------------------------------------------------------
# Parameter regression
# --------------------------------------------------------------------------------------

def _pre_event_features(omni: pd.DataFrame, times: pd.Series) -> pd.DataFrame:
    """Trailing PRE_WINDOW_H window ending at the CME time (strictly before it)."""
    omni = omni.sort_values("timestamp_utc").reset_index(drop=True)
    feats = pd.DataFrame({"timestamp_utc": omni["timestamp_utc"]})
    for c in CME_COLS:
        s = omni[c].astype(float)
        feats[f"pre_{c}_mean"] = s.rolling(PRE_WINDOW_H, min_periods=2).mean().shift(1)
        feats[f"pre_{c}_std"] = s.rolling(PRE_WINDOW_H, min_periods=2).std().shift(1)
        feats[f"pre_{c}_last"] = s.shift(1)
    feats = feats.sort_values("timestamp_utc")
    q = pd.DataFrame({"timestamp_utc": pd.to_datetime(times, utc=True)}).sort_values("timestamp_utc")
    merged = pd.merge_asof(q, feats, on="timestamp_utc", direction="backward",
                           tolerance=pd.Timedelta(2, unit="h"))
    return merged


def _aia_previous_day(aia_path, times: pd.Series) -> pd.DataFrame:
    aia = pd.read_parquet(aia_path)
    aia["date"] = pd.to_datetime(aia["date"]).dt.tz_localize(None)
    aia = aia.sort_values("date")
    q = pd.DataFrame({"date": pd.to_datetime(times, utc=True).dt.tz_localize(None).dt.normalize()})
    # previous day's image only
    q["date"] = q["date"] - pd.Timedelta(1, unit="D")
    return pd.merge_asof(q.sort_values("date"), aia, on="date", direction="backward",
                         tolerance=pd.Timedelta(3, unit="D"))


def build_cme_parameter_table(root_paths, min_year: int = 2010) -> tuple[pd.DataFrame, list[str]]:
    import pandas as pd

    cat = pd.read_parquet(root_paths["cme_dir"] / "cme_catalog.parquet")
    cat["t"] = pd.to_datetime(cat["observation_time"], utc=True)
    cat = cat[cat["t"].dt.year >= min_year].copy()
    cat = cat.dropna(subset=["linear_speed_kms", "width_deg", "central_pa_deg"])
    cat = cat.sort_values("t").reset_index(drop=True)
    omni = load_omni()
    pre = _pre_event_features(omni, cat["t"])
    aia = _aia_previous_day(root_paths["processed"] / "aia_features.parquet", cat["t"])

    feat = pd.concat([pre.drop(columns=["timestamp_utc"]).reset_index(drop=True),
                      aia.drop(columns=["date"]).reset_index(drop=True)], axis=1)
    feat["month_sin"] = np.sin(2 * np.pi * cat["t"].dt.month / 12)
    feat["month_cos"] = np.cos(2 * np.pi * cat["t"].dt.month / 12)
    feat = feat.loc[:, ~feat.columns.duplicated()]
    feat.insert(0, "timestamp_utc", cat["t"].values)
    feat["y_speed"] = cat["linear_speed_kms"].to_numpy()
    feat["y_width"] = cat["width_deg"].to_numpy()
    pa = np.deg2rad(cat["central_pa_deg"].to_numpy(dtype=float))
    feat["y_pa_sin"] = np.sin(pa)
    feat["y_pa_cos"] = np.cos(pa)
    feat["y_pa_deg"] = cat["central_pa_deg"].to_numpy()
    feat["is_halo"] = cat["is_halo"].astype(int).to_numpy()
    cols = [c for c in feat.columns if c not in
            ("timestamp_utc", "y_speed", "y_width", "y_pa_sin", "y_pa_cos", "y_pa_deg", "is_halo")]
    return feat, cols


def run_parameter_regression(table: pd.DataFrame, cols: list[str], out_dir,
                             years=((2010, 2016), (2017, 2019), (2020, 2026))) -> dict:

    import joblib
    import lightgbm as lgb
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    t = pd.to_datetime(table["timestamp_utc"])
    y = pd.Series(t.dt.year, index=table.index)
    parts = {
        "train": table[(y >= years[0][0]) & (y <= years[0][1])],
        "val": table[(y >= years[1][0]) & (y <= years[1][1])],
        "test": table[(y >= years[2][0]) & (y <= years[2][1])],
    }
    targets = ["y_speed", "y_width", "y_pa_sin", "y_pa_cos"]
    out: dict[str, Any] = {"n": {k: int(len(v)) for k, v in parts.items()},
                           "tasks": {}}
    for tgt in targets:
        Xtr, ytr = parts["train"][cols], parts["train"][tgt]
        Xva, yva = parts["val"][cols], parts["val"][tgt]
        Xte, yte = parts["test"][cols], parts["test"][tgt]
        med = float(ytr.median())
        models = {
            "median": None,
            "ridge": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                               ("m", Ridge(alpha=1.0))]),
            "lightgbm": lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                                          subsample=0.8, colsample_bytree=0.8, random_state=42,
                                          n_jobs=-1, verbosity=-1),
        }
        rec: dict[str, Any] = {}
        for mname, model in models.items():
            if model is None:
                pva = np.full(len(Xva), med)
                pte = np.full(len(Xte), med)
            else:
                model.fit(Xtr, ytr)
                pva, pte = model.predict(Xva), model.predict(Xte)
                joblib.dump(model, out_dir / f"{mname}_{tgt}.joblib")
            rec[mname] = {
                "val": E.metrics(yva, pva), "test": E.metrics(yte, pte),
                "test_ci_mae": E.block_bootstrap_ci(yte, pte, block=1, n_boot=300),
            }
            pd.DataFrame({"timestamp": parts["test"]["timestamp_utc"].to_numpy(),
                          "y_true": yte.to_numpy(), "y_pred": pte}
                         ).to_parquet(out_dir / f"{mname}_{tgt}_test.parquet", index=False)
        out["tasks"][tgt] = rec
        best = min(("median", "ridge", "lightgbm"), key=lambda m: rec[m]["val"]["MAE"])
        out["tasks"][tgt]["selected"] = best
        print(f"[cme-param {tgt:9s}] selected={best:9s} "
              f"val MAE={rec[best]['val']['MAE']:.3f} test MAE={rec[best]['test']['MAE']:.3f} "
              f"R2={rec[best]['test']['R2']:.4f} n={rec[best]['test']['n']}", flush=True)
    return out


def occurrence_table_markdown(occ: dict) -> str:
    """``occ`` is ``{label_kind: {window: {...}}}`` (halo first, then any)."""
    lines = ["| Label | Window | Model | PR-AUC | ROC-AUC | Brier | Base rate | "
             "Precision | Recall | F1 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for kind, per_window in occ.items():
        for w, d in per_window.items():
            for m, r in d["models"].items():
                tt = r["test"]
                if m == "climatology":
                    lines.append(f"| {kind} | {w} | climatology (no skill) | "
                                 f"{tt['pr_auc']:.4f} | n/a | {tt['brier']:.4f} | "
                                 f"{tt['base_rate']:.4f} | n/a | n/a | n/a |")
                    continue
                lines.append(f"| {kind} | {w} | {m} | {tt['pr_auc']:.4f} | "
                             f"{tt['roc_auc']:.4f} | {tt['brier']:.4f} | "
                             f"{tt['base_rate']:.4f} | {tt['precision']:.4f} | "
                             f"{tt['recall']:.4f} | {tt['f1']:.4f} |")
    lines += ["",
              "A climatological forecast (constant train base rate) has PR-AUC equal to the "
              "base rate by definition; any model at or below that line carries no usable "
              "signal. The F1-maximising threshold degenerates to \"predict positive "
              "everywhere\" when the base rate is very high, which is exactly why accuracy "
              "is not used here.",
              "",
              "`halo` counts only halo CMEs (the Earth-directed candidates, ~12% of the "
              "catalogue). `any` counts every catalogued CME and is a diagnostic: with "
              "several CMEs detected per day the label is dominated by the base rate and "
              "cannot be forecast from L1 state."]
    return "\n".join(lines)
