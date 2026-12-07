"""Stage 44 — Task C: Earth-directed CME classification, plus the missing section-8
metrics (DEC-068).

Task C
------
One sample per catalogued CDAW CME from ``min_year`` (the same row filter as the
parameter table: non-null linear speed, width and central PA), label = ``is_halo``,
fixed before any run. Two pre-registered arms answer two different questions:

``forecast``
    Can conditions that existed *before* the eruption say where the CME goes?
    Features are the trailing 6 h L1 window, the previous day's AIA summary and
    month sin/cos — exactly the feature builder of ``build_cme_parameter_table``,
    so the arm is directly comparable with stage 16.
``nowcast``
    What does the first coronagraph appearance say? The eruption-time catalogue
    quantities available at first appearance are added (``linear_speed_kms``,
    ``speed2_final_kms``, ``speed2_20rs_kms``, ``accel_mss``, ``mass_g``), while
    ``width_deg``, ``central_pa_deg`` and ``mpa_deg`` are excluded on purpose:
    CDAW derives the halo flag from apparent width and position angle, so a model
    reading those columns would read the label's own definition.

Selection is by validation PR-AUC only; the classification threshold is fixed on
validation by maximum F1 and then frozen; the test block is read once (DEC-006).

Section-8 supplement
--------------------
Accuracy + confusion matrix for the already-fitted stage-15 occurrence thresholds
are rendered from the saved ``occurrence.json``, and median absolute error for the
four stage-16 CME-parameter targets is computed from the saved ``*_test.parquet``
predictions. Nothing is re-fitted, nothing is re-selected and no test block is
read for the first time by either addition.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import eval as E
from .cme_tasks import build_cme_parameter_table

LABEL = "is_halo"
#: eruption-time quantities of the nowcast arm (DEC-068)
NOWCAST_COLS = ["linear_speed_kms", "speed2_final_kms", "speed2_20rs_kms",
                "accel_mss", "mass_g"]
#: CDAW derives ``is_halo`` from these, so they may never enter a feature list
EXCLUDED_FROM_NOWCAST = ("width_deg", "central_pa_deg", "mpa_deg")
CANDIDATES = ("logistic", "lightgbm")
ARMS = ("forecast", "nowcast")
YEARS = ((2010, 2016), (2017, 2019), (2020, 2026))


# --------------------------------------------------------------------------------------
# Table
# --------------------------------------------------------------------------------------

def nowcast_columns(forecast_cols) -> list[str]:
    """Forecast features plus the eruption-time quantities; never the label's own."""
    cols = list(forecast_cols) + list(NOWCAST_COLS)
    leaked = sorted(set(cols) & set(EXCLUDED_FROM_NOWCAST))
    if leaked:
        raise ValueError(f"nowcast arm would read the label's own definition: {leaked}")
    overlap = sorted(set(forecast_cols) & set(NOWCAST_COLS))
    if overlap:
        raise ValueError(f"nowcast columns already in the forecast arm: {overlap}")
    return cols


def _same_rows(a, b) -> bool:
    """Row-order equality of two timestamp columns, compared as UTC strings."""
    sa = pd.to_datetime(a, utc=True).dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy()
    sb = pd.to_datetime(b, utc=True).dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy()
    return bool(np.array_equal(sa, sb))


def build_earth_directed_table(root_paths, min_year: int = 2010):
    """Return ``(table, forecast_cols, nowcast_cols)`` for Task C.

    The feature half is stage 16's own builder, so the forecast arm is byte-for-byte
    the parameter table's feature set; the catalogue is re-filtered with the same
    three-column rule purely to attach the eruption-time quantities, and the row
    alignment is asserted rather than assumed.
    """
    table, forecast_cols = build_cme_parameter_table(root_paths, min_year=min_year)

    cat = pd.read_parquet(root_paths["cme_dir"] / "cme_catalog.parquet")
    cat["t"] = pd.to_datetime(cat["observation_time"], utc=True)
    cat = cat[cat["t"].dt.year >= min_year]
    cat = cat.dropna(subset=["linear_speed_kms", "width_deg", "central_pa_deg"])
    cat = cat.sort_values("t").reset_index(drop=True)

    if len(cat) != len(table):
        raise RuntimeError(f"catalogue filter produced {len(cat)} rows, the parameter "
                           f"table holds {len(table)}: the two builders disagree")
    if not _same_rows(table["timestamp_utc"], cat["t"]):
        raise RuntimeError("catalogue rows are not aligned with the parameter table")
    missing = [c for c in NOWCAST_COLS if c not in cat.columns]
    if missing:
        raise KeyError(f"catalogue lacks the nowcast columns: {missing}")

    out = table.copy()
    for c in NOWCAST_COLS:
        out[c] = cat[c].to_numpy()
    return out, list(forecast_cols), nowcast_columns(forecast_cols)


# --------------------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------------------

def _fit(name: str, Xtr, ytr, Xva, Xte, seed: int = 42):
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


def best_threshold(y, s) -> float:
    """Validation-F1 maximum; frozen before any test prediction is scored."""
    from sklearn.metrics import precision_recall_curve

    prec, rec, thr = precision_recall_curve(np.asarray(y).astype(int), np.asarray(s))
    denom = prec + rec
    f1 = np.divide(2 * prec * rec, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(thr[np.argmax(f1[:-1])]) if len(thr) else 0.5


def split_years(table: pd.DataFrame, years=YEARS) -> dict[str, pd.DataFrame]:
    t = pd.to_datetime(table["timestamp_utc"])
    y = pd.Series(t.dt.year, index=table.index)
    return {
        "train": table[(y >= years[0][0]) & (y <= years[0][1])],
        "val": table[(y >= years[1][0]) & (y <= years[1][1])],
        "test": table[(y >= years[2][0]) & (y <= years[2][1])],
    }


def _score_block(y, s, thr: float) -> dict:
    return {"pr_auc": E.pr_auc(y, s), "roc_auc": E.roc_auc(y, s),
            "brier": E.brier(y, s), "base_rate": float(np.mean(np.asarray(y))),
            **E.threshold_report(y, s, thr)}


def _const_block(y, c: float) -> dict:
    y = np.asarray(y)
    return {"pr_auc": E.pr_auc(y, np.full(len(y), c)),
            "roc_auc": E.roc_auc(y, np.full(len(y), c)),
            "brier": E.brier(y, np.full(len(y), c)),
            "base_rate": float(np.mean(y))}


def run_earth_directed(table: pd.DataFrame, forecast_cols, nowcast_cols, out_dir,
                       years=YEARS, seed: int = 42, block: int = 24,
                       n_boot: int = 400) -> dict:
    """Fit both arms x both candidates; select on validation PR-AUC; test once."""
    out: dict[str, Any] = {"decision": "DEC-068", "label": LABEL,
                           "years": [list(y) for y in years], "arms": {}}
    parts = split_years(table, years)
    label = table[LABEL].astype(int)
    out["n"] = {k: int(len(v)) for k, v in parts.items()}
    out["base_rate"] = {k: float(label.loc[v.index].mean()) for k, v in parts.items()}
    if any(out["base_rate"][k] in (0.0, 1.0) for k in out["base_rate"]):
        raise RuntimeError(f"a split is single-class, PR-AUC is undefined: "
                           f"{out['base_rate']}")

    for arm, cols in (("forecast", forecast_cols), ("nowcast", nowcast_cols)):
        Xtr, ytr = parts["train"][cols], label.loc[parts["train"].index]
        Xva, yva = parts["val"][cols], label.loc[parts["val"].index]
        Xte, yte = parts["test"][cols], label.loc[parts["test"].index]
        base = float(ytr.mean())
        models: dict[str, Any] = {}
        for mname in CANDIDATES:
            model, pva, pte = _fit(mname, Xtr, ytr, Xva, Xte, seed=seed)
            thr = best_threshold(yva.to_numpy(), pva)
            models[mname] = {
                "threshold": thr,
                "val": _score_block(yva.to_numpy(), pva, thr),
                "test": _score_block(yte.to_numpy(), pte, thr),
                # events are ordered in time and locally dependent: a 24-event
                # moving block keeps that dependence inside every resample
                "test_ci": {
                    "pr_auc": E.block_bootstrap_ci_generic(
                        yte.to_numpy(), pte, E.pr_auc, block=block, n_boot=n_boot,
                        seed=seed),
                    "roc_auc": E.block_bootstrap_ci_generic(
                        yte.to_numpy(), pte, E.roc_auc, block=block, n_boot=n_boot,
                        seed=seed),
                },
                "n": {"train": int(len(Xtr)), "val": int(len(Xva)),
                      "test": int(len(Xte))},
            }
            for split, pred in (("val", pva), ("test", pte)):
                pd.DataFrame({"timestamp": parts[split]["timestamp_utc"].to_numpy(),
                              "y_true": (label.loc[parts[split].index]).to_numpy(),
                              "y_pred": pred}
                             ).to_parquet(out_dir / f"ed_{arm}_{mname}_{split}.parquet",
                                          index=False)
        # climatology: the constant train base rate, which carries no information
        models["climatology"] = {"val": _const_block(yva.to_numpy(), base),
                                 "test": _const_block(yte.to_numpy(), base)}
        selected = max(CANDIDATES, key=lambda m: models[m]["val"]["pr_auc"])
        out["arms"][arm] = {"n_features": len(cols), "features": list(cols),
                            "base_rate_train": base, "selected": selected,
                            "models": models}
        r = models[selected]["test"]
        print(f"[task-C {arm:8s}] features={len(cols):3d} "
              f"selected={selected:9s} val PR-AUC={models[selected]['val']['pr_auc']:.4f} "
              f"test PR-AUC={r['pr_auc']:.4f} ROC-AUC={r['roc_auc']:.4f} "
              f"acc={r['accuracy']:.4f} base={r['base_rate']:.4f}", flush=True)
    return out


# --------------------------------------------------------------------------------------
# Section-8 supplement (no model is re-fitted by anything below)
# --------------------------------------------------------------------------------------

def occurrence_confusion(occ: dict) -> dict:
    """Accuracy + tp/fp/fn/tn of the saved stage-15 thresholds, re-read from JSON."""
    out: dict[str, Any] = {}
    for kind, per_window in occ.items():
        for w, d in per_window.items():
            for mname, r in d["models"].items():
                if mname == "climatology":
                    continue
                tt = r["test"]
                out.setdefault(kind, {}).setdefault(str(w), {})[mname] = {
                    "threshold": r["threshold"],
                    "accuracy": tt["accuracy"],
                    "tp": tt["tp"], "fp": tt["fp"], "fn": tt["fn"], "tn": tt["tn"],
                    "precision": tt["precision"], "recall": tt["recall"],
                    "f1": tt["f1"], "n_test": r.get("n_test"),
                    "base_rate": tt.get("base_rate"),
                }
    return out


def parameter_medae(exp05_dir) -> dict:
    """Median absolute error of the four stage-16 targets from saved predictions."""
    out: dict[str, Any] = {}
    for f in sorted(Path(exp05_dir).glob("*_test.parquet")):
        stem = f.name[: -len("_test.parquet")]
        d = pd.read_parquet(f)
        y = d["y_true"].to_numpy(dtype=float)
        p = d["y_pred"].to_numpy(dtype=float)
        ok = np.isfinite(y) & np.isfinite(p)
        if not ok.any():
            continue
        out[stem] = {"medae": float(np.median(np.abs(y[ok] - p[ok]))),
                     "mae": float(np.mean(np.abs(y[ok] - p[ok]))),
                     "n": int(ok.sum())}
    return out


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------

def earth_directed_markdown(res: dict) -> str:
    head = ("| Arm | Model | n test | PR-AUC | ROC-AUC | Brier | Base rate | "
            "Threshold | Accuracy | Precision | Recall | F1 |")
    lines = [head, "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, d in res["arms"].items():
        n_test = d["models"][CANDIDATES[0]]["n"]["test"]
        for mname, r in d["models"].items():
            tt = r["test"]
            if mname == "climatology":
                lines.append(f"| {arm} | climatology (no skill) | {n_test} | "
                             f"{tt['pr_auc']:.4f} | {tt['roc_auc']:.4f} | "
                             f"{tt['brier']:.4f} | {tt['base_rate']:.4f} | n/a | n/a "
                             "| n/a | n/a | n/a |")
                continue
            lines.append(
                f"| {arm} | {mname} | {n_test} | {tt['pr_auc']:.4f} | "
                f"{tt['roc_auc']:.4f} | {tt['brier']:.4f} | {tt['base_rate']:.4f} | "
                f"{r['threshold']:.4f} | {tt['accuracy']:.4f} | "
                f"{tt['precision']:.4f} | {tt['recall']:.4f} | {tt['f1']:.4f} |")
    lines += ["",
              "Confusion matrix on the test block at the validation-frozen threshold:",
              "",
              "| Arm | Model | TP | FP | FN | TN |", "|---|---|---|---|---|---|"]
    for arm, d in res["arms"].items():
        for mname, r in d["models"].items():
            if mname == "climatology":
                continue
            tt = r["test"]
            lines.append(f"| {arm} | {mname} | {tt['tp']} | {tt['fp']} | {tt['fn']} | "
                         f"{tt['tn']} |")
    lines += [
        "",
        "Selection is by validation PR-AUC only and the threshold by validation F1, "
        "both frozen before the test block is scored (DEC-006, DEC-068); accuracy and "
        "the confusion matrix are reported for completeness and never select anything.",
        "",
        "The nowcast arm adds the eruption-time speed, acceleration and mass but "
        "excludes angular width and position angle, because CDAW derives `is_halo` "
        "from apparent width and position angle — a model reading them would decode "
        "the label rather than predict it.",
        "",
        "A climatological forecast (constant train base rate) scores PR-AUC equal to "
        "the test base rate by definition; a model at or below that line carries no "
        "usable signal.",
    ]
    return "\n".join(lines)


def supplement_markdown(occ: dict, med: dict) -> str:
    bases = [r["base_rate"] for d in occ.values() for v in d.values()
             for r in v.values() if r.get("base_rate") is not None]
    base_txt = (f"with base rates from {min(bases):.3f} to {max(bases):.3f} "
                if bases else "with base rates that differ by cell ")
    lines = ["### Classification accuracy and confusion matrix (stage 15, saved "
             "thresholds)", "",
             "| Label | Window | Model | Threshold | Accuracy | Base rate | "
             "TP | FP | FN | TN |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for kind in sorted(occ):
        for w in sorted(occ[kind], key=lambda x: int(x.rstrip("h"))):
            for mname, r in occ[kind][w].items():
                b = (f"{r['base_rate']:.4f}" if r.get("base_rate") is not None
                     else "n/a")
                lines.append(f"| {kind} | {w} | {mname} | {r['threshold']:.4f} | "
                             f"{r['accuracy']:.4f} | {b} | {r['tp']} | {r['fp']} | "
                             f"{r['fn']} | {r['tn']} |")
    lines += ["",
              "Accuracy is shown next to PR-AUC, never instead of it: "
              + base_txt +
              "an always-yes classifier scores high while carrying "
              "no information.",
              "",
              "### CME parameter regression: median absolute error (stage 16, saved "
              "predictions)", "",
              "| Target | Model | MedAE | MAE | n |", "|---|---|---|---|---|"]
    for stem in sorted(med):
        r = med[stem]
        model, _, target = stem.partition("_")
        lines.append(f"| {target} | {model} | {r['medae']:.4f} | {r['mae']:.4f} | "
                     f"{r['n']:,} |")
    lines += ["",
              "Median absolute error is robust to the occasional very large miss that "
              "inflates MAE; both are computed from the predictions on disk, so no "
              "model was re-fitted to produce this table."]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Strict JSON
# --------------------------------------------------------------------------------------

def _finite(o: Any) -> Any:
    """Replace non-finite floats with null so the artefact is strict JSON."""
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, np.generic):
        return _finite(o.item())
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def dump_strict(obj: Any, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_finite(obj), f, indent=2, allow_nan=False, default=str)
