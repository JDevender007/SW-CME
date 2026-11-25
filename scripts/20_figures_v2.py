"""Stage 20 — figures. Every figure is 300 DPI PNG + vector PDF + its source CSV."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2.dataset import HORIZONS_T1, PARAMS, load_omni  # noqa: E402
from vssc_sw.v2.plots import PALETTE, annotate_n, save  # noqa: E402

P_LABEL = {p: m["label"] for p, m in PARAMS.items()}


def _selected() -> dict:
    """{(param, horizon): model label} from the validation-selected table."""
    sel = pd.read_csv(paths()["results"] / "exp_03_trees" / "selected_models.csv")
    return {(r["param"], int(r["horizon_h"])): r["selected_model"] for _, r in sel.iterrows()}


def _sel_pred(pred: Path, sel: dict, param: str, h: int) -> Path:
    return pred / f"{sel[(param, h)]}_{param}_{h}h_test.parquet"


def _load_json(p: Path):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fig_coverage(figdir: Path) -> dict:
    omni = load_omni()
    ai = pd.read_parquet(paths()["processed"] / "aia_features.parquet")
    cat = pd.read_parquet(paths()["cme_dir"] / "cme_catalog.parquet")
    cat["yr"] = pd.to_datetime(cat["observation_time"], utc=True).dt.year
    cme_year = cat[cat["yr"] >= 2010]["yr"].value_counts().sort_index()
    aia_dates = pd.to_datetime(ai["date"]).dt.to_period("M").value_counts().sort_index()
    hour_m = omni.set_index("timestamp_utc").resample("MS").size()

    fig, axes = plt.subplots(3, 1, figsize=(7.0, 5.6), sharex=True)
    axes[0].plot(hour_m.index, hour_m.values, color=PALETTE[0], lw=0.9)
    axes[0].set_ylabel("OMNI hours / month")
    axes[0].set_ylim(0, hour_m.max() * 1.15)
    axes[1].bar(cme_year.index, cme_year.values, color=PALETTE[1], width=0.8)
    axes[1].set_ylabel("CDAW CMEs / year")
    axes[2].plot(aia_dates.index.to_timestamp(), aia_dates.values, color=PALETTE[3], lw=1.2)
    axes[2].set_ylabel("AIA days / month")
    axes[2].set_xlabel("Year")
    axes[0].set_title("Data coverage: hourly OMNI, CDAW CME catalogue, daily AIA imagery")
    data = pd.DataFrame({"omni_hours": hour_m.values}, index=hour_m.index)
    return save(fig, figdir, "fig01_dataset_coverage",
                pd.DataFrame({"period": [str(i) for i in hour_m.index],
                              "omni_hours": hour_m.values}))


def fig_forecast_example(figdir: Path, pred: Path) -> dict:
    sel = _selected()
    frames = {}
    for h in (1, 6, 24):
        p = _sel_pred(pred, sel, "flow_speed_kms", h)
        if p.exists():
            frames[h] = pd.read_parquet(p)
    if not frames:
        return {}
    ts = frames[1]["timestamp"]
    start = ts.iloc[len(ts) // 2]
    win = (ts >= start) & (ts < start + pd.Timedelta(days=21))
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.plot(ts[win], frames[1]["y_true"][win], color="black", lw=1.0, label="observed")
    for i, h in enumerate(sorted(frames)):
        ax.plot(frames[h]["timestamp"][win], frames[h]["y_pred"][win],
                color=PALETTE[i + 1], lw=0.9, alpha=0.9, label=f"+{h} h forecast")
    ax.set_ylabel("Vsw (km/s)")
    ax.set_xlabel("Time (UTC)")
    ax.legend(loc="upper right", ncol=4)
    ax.set_title("Example test-period segment: observed and forecast solar wind speed")
    data = pd.DataFrame({"timestamp": ts[win].values,
                         "observed": frames[1]["y_true"][win].values})
    for h in frames:
        data[f"pred_{h}h"] = frames[h]["y_pred"][win].values
    return save(fig, figdir, "fig02_forecast_example", data)


def fig_mae_vs_horizon(figdir: Path) -> dict:
    tab = pd.read_csv(paths()["results"] / "exp_03_trees" / "tree_models.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.4), sharex=True)
    data_rows = []
    for ax, p in zip(axes.ravel(), PARAMS):
        sub = tab[tab["param"] == p]
        for i, m in enumerate(sorted(sub["model"].unique())):
            s = sub[sub["model"] == m].sort_values("horizon_h")
            ax.plot(s["horizon_h"], s["test_MAE"], marker="o", ms=3,
                    color=PALETTE[i], label=m)
            for _, r in s.iterrows():
                data_rows.append({"param": p, "model": m, "horizon_h": r["horizon_h"],
                                  "test_MAE": r["test_MAE"]})
        ax.set_title(P_LABEL[p])
        ax.set_xlabel("Forecast horizon (h)")
        ax.set_ylabel("Test MAE")
        ax.set_xscale("log")
        ax.set_xticks(list(HORIZONS_T1))
        ax.set_xticklabels([str(h) for h in HORIZONS_T1])
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("Test error growth with forecast horizon (all four parameters)", y=1.01)
    fig.tight_layout()
    return save(fig, figdir, "fig03_mae_vs_horizon", pd.DataFrame(data_rows))


def fig_skill_heatmap(figdir: Path) -> dict:
    tab = pd.read_csv(paths()["results"] / "exp_03_trees" / "tree_models.csv")
    sel = tab[tab["selected"]].copy()
    mat = sel.pivot_table(index="param", columns="horizon_h", values="skill_vs_persistence")
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    im = ax.imshow(mat.values * 100, cmap="RdBu_r", vmin=-20, vmax=20, aspect="auto")
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels([f"+{c} h" for c in mat.columns])
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels([P_LABEL[i] for i in mat.index])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j] * 100
            ax.text(j, i, f"{v:+.1f}%", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 10 else "black")
    fig.colorbar(im, ax=ax, label="MAE improvement vs persistence (%)")
    ax.set_title("Selected model skill relative to persistence (test period)")
    ax.grid(False)
    out = mat.reset_index().melt(id_vars="param", var_name="horizon_h", value_name="skill")
    return save(fig, figdir, "fig04_skill_vs_persistence", out)


def fig_scatter(figdir: Path, pred: Path) -> dict:
    sel = _selected()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    rows = []
    for ax, h in zip(axes, (1, 24)):
        p = _sel_pred(pred, sel, "flow_speed_kms", h)
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        ax.scatter(df["y_true"], df["y_pred"], s=1.5, alpha=0.15, color=PALETTE[0],
                   edgecolors="none", rasterized=True)
        lim = [min(df["y_true"].min(), df["y_pred"].min()),
               max(df["y_true"].max(), df["y_pred"].max())]
        ax.plot(lim, lim, color=PALETTE[1], lw=0.8)
        mae = float(np.mean(np.abs(df["y_true"] - df["y_pred"])))
        r2 = 1 - float(np.sum((df["y_true"] - df["y_pred"]) ** 2) /
                       np.sum((df["y_true"] - df["y_true"].mean()) ** 2))
        ax.set_title(f"+{h} h   MAE {mae:.2f} km/s   R² {r2:.3f}")
        ax.set_xlabel("Observed Vsw (km/s)")
        ax.set_ylabel("Forecast Vsw (km/s)")
        rows.append({"horizon_h": h, "y_true": df["y_true"].values,
                     "y_pred": df["y_pred"].values})
    fig.suptitle("Forecast–observation parity, test period", y=1.02)
    fig.tight_layout()
    data = pd.concat([pd.DataFrame(r) for r in rows], ignore_index=True)
    return save(fig, figdir, "fig05_scatter_vsw", data)


def fig_residuals(figdir: Path, pred: Path) -> dict:
    sel = _selected()
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    rows = []
    for i, h in enumerate((1, 6, 24)):
        p = _sel_pred(pred, sel, "flow_speed_kms", h)
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        r = (df["y_pred"] - df["y_true"]).to_numpy()
        ax.hist(r, bins=120, range=(-120, 120), histtype="step", lw=1.1,
                color=PALETTE[i], label=f"+{h} h  (sd {r.std():.1f})")
        rows.append(pd.DataFrame({"horizon_h": h, "residual": r}))
    ax.set_xlabel("Forecast error (km/s)")
    ax.set_ylabel("Count")
    ax.legend()
    ax.set_title("Residual distribution, Vsw, test period")
    return save(fig, figdir, "fig06_residuals_vsw", pd.concat(rows, ignore_index=True))


def fig_occurrence(figdir: Path) -> dict:
    from sklearn.metrics import precision_recall_curve
    occ_dir = paths()["results"] / "exp_04_cme_occurrence"
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7), sharey=True)
    rows = []
    for ax, w in zip(axes, ("6h", "12h", "24h")):
        for i, m in enumerate(("lightgbm", "logistic")):
            f = occ_dir / f"occur_halo_{m}_{w}_test.parquet"
            if not f.exists():
                continue
            df = pd.read_parquet(f)
            prec, rec, _ = precision_recall_curve(df["y_true"], df["y_pred"])
            base = df["y_true"].mean()
            ax.plot(rec, prec, color=PALETTE[i], lw=1.2, label=m)
            rows.append(pd.DataFrame({"label_kind": "halo", "window": w, "model": m,
                                      "recall": rec, "precision": prec}))
        ax.axhline(base, color="#888888", ls="--", lw=0.8)
        ax.set_title(f"halo CME, window {w}")
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Precision")
    axes[0].legend(loc="upper right")
    fig.suptitle("Halo-CME occurrence: precision–recall (dashed = climatological base rate)",
                 y=1.02)
    fig.tight_layout()
    return save(fig, figdir, "fig07_occurrence_pr", pd.concat(rows, ignore_index=True))


def fig_reliability(figdir: Path) -> dict:
    occ_dir = paths()["results"] / "exp_04_cme_occurrence"
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.plot([0, 1], [0, 1], color="#888888", ls="--", lw=0.8)
    rows = []
    for i, w in enumerate(("6h", "12h", "24h")):
        f = occ_dir / f"occur_halo_lightgbm_{w}_test.parquet"
        if not f.exists():
            continue
        df = pd.read_parquet(f)
        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(df["y_pred"], bins) - 1, 0, 9)
        xs, ys = [], []
        for b in range(10):
            m = idx == b
            if m.sum() >= 20:
                xs.append(float(df["y_pred"][m].mean()))
                ys.append(float(df["y_true"][m].mean()))
                rows.append({"window": w, "bin": b, "mean_pred": xs[-1], "observed": ys[-1],
                             "n": int(m.sum())})
        ax.plot(xs, ys, marker="o", ms=3, lw=1.0, color=PALETTE[i], label=f"{w}")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.legend()
    ax.set_title("Reliability of the halo-CME occurrence probability")
    return save(fig, figdir, "fig08_reliability", pd.DataFrame(rows))


def fig_cme_params(figdir: Path) -> dict:
    d = paths()["results"] / "exp_05_cme_parameters"
    meta = _load_json(d / "cme_parameters.json")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    rows = []
    for ax, tgt, label, unit in ((axes[0], "y_speed", "CME linear speed", "km/s"),
                                 (axes[1], "y_width", "CME angular width", "deg")):
        best = meta["tasks"][tgt]["selected"]
        f = d / f"{best}_{tgt}_test.parquet"
        if not f.exists():
            continue
        df = pd.read_parquet(f)
        ax.scatter(df["y_true"], df["y_pred"], s=3, alpha=0.25, color=PALETTE[0],
                   edgecolors="none", rasterized=True)
        lim = [min(df["y_true"].min(), df["y_pred"].min()),
               max(df["y_true"].max(), df["y_pred"].max())]
        ax.plot(lim, lim, color=PALETTE[1], lw=0.8)
        mae = float(np.mean(np.abs(df["y_true"] - df["y_pred"])))
        ax.set_title(f"{label} ({best})\nMAE {mae:.1f} {unit}   n={len(df)}")
        ax.set_xlabel(f"Observed ({unit})")
        ax.set_ylabel(f"Predicted ({unit})")
        rows.append(pd.DataFrame({"target": tgt, "model": best, "y_true": df["y_true"],
                                  "y_pred": df["y_pred"]}))
    fig.suptitle("CME parameter regression (pre-event L1 state + previous-day AIA)", y=1.02)
    fig.tight_layout()
    return save(fig, figdir, "fig09_cme_parameters", pd.concat(rows, ignore_index=True))


def fig_conformal(figdir: Path) -> dict:
    f = paths()["results"] / "exp_06_uncertainty" / "conformal.csv"
    if not f.exists():
        return {}
    df = pd.read_csv(f)
    d90 = df[df["level"] == "90pct"]
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    params = list(PARAMS)
    width = 0.8 / len(HORIZONS_T1)
    for i, p in enumerate(params):
        s = d90[d90["param"] == p].set_index("horizon_h").reindex(HORIZONS_T1)
        x = np.arange(len(HORIZONS_T1)) + i * width
        ax.bar(x, s["coverage"], width=width, color=PALETTE[i], label=P_LABEL[p])
    ax.axhline(0.90, color="#333333", ls="--", lw=0.9)
    ax.set_xticks(np.arange(len(HORIZONS_T1)) + 0.4 - width / 2)
    ax.set_xticklabels([f"+{h} h" for h in HORIZONS_T1])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Empirical coverage")
    ax.legend(ncol=4, loc="lower left")
    ax.set_title("Split-conformal 90 % intervals: achieved test coverage")
    return save(fig, figdir, "fig10_conformal_coverage", d90)


def fig_importance(figdir: Path) -> dict:
    f = paths()["results"] / "exp_06_uncertainty" / "feature_importance_vsw_1h.csv"
    if not f.exists():
        return {}
    meta = _load_json(paths()["results"] / "exp_06_uncertainty" / "feature_importance_vsw_1h.json")
    col = "value" if "value" in pd.read_csv(f, nrows=0).columns else "gain"
    df = pd.read_csv(f).head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.barh(df["feature"], df[col], color=PALETTE[0])
    ax.set_xlabel(meta.get("importance_type", col))
    ax.set_title(f"Top predictors, Vsw +1 h ({meta.get('model', 'selected model')})")
    return save(fig, figdir, "fig11_feature_importance", df)


def fig_solar_cycle(figdir: Path) -> dict:
    omni = load_omni().set_index("timestamp_utc")
    monthly = omni["flow_speed_kms"].resample("MS").mean()
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.plot(monthly.index, monthly.values, color=PALETTE[0], lw=0.9)
    for lo, hi, lab in (("2010-01-01", "2016-12-31", "train"),
                        ("2017-01-01", "2019-12-31", "validation"),
                        ("2020-01-01", "2026-01-10", "test")):
        ax.axvspan(pd.Timestamp(lo), pd.Timestamp(hi), alpha=0.10,
                   color={"train": "#4f81bd", "validation": "#9bbb59", "test": "#c0504d"}[lab])
        ax.text(pd.Timestamp(lo), ax.get_ylim()[1] * 0.98, f" {lab}", fontsize=7, va="top")
    ax.set_ylabel("Monthly mean Vsw (km/s)")
    ax.set_title("Solar-cycle context of the chronological split")
    return save(fig, figdir, "fig12_solar_cycle",
                pd.DataFrame({"timestamp": monthly.index, "vsw_monthly_mean": monthly.values}))


def main():
    P = paths()
    figdir = P["figures"] / "v2"
    figdir.mkdir(parents=True, exist_ok=True)
    pred = P["predictions"] / "v2"
    index = []
    for fn in (lambda: fig_coverage(figdir),
               lambda: fig_forecast_example(figdir, pred),
               lambda: fig_mae_vs_horizon(figdir),
               lambda: fig_skill_heatmap(figdir),
               lambda: fig_scatter(figdir, pred),
               lambda: fig_residuals(figdir, pred),
               lambda: fig_occurrence(figdir),
               lambda: fig_reliability(figdir),
               lambda: fig_cme_params(figdir),
               lambda: fig_conformal(figdir),
               lambda: fig_importance(figdir),
               lambda: fig_solar_cycle(figdir)):
        try:
            rec = fn()
            if rec:
                index.append(rec)
                print(f"[figure] {rec['name']}", flush=True)
        except Exception as exc:
            print(f"[figure] FAILED {fn}: {type(exc).__name__}: {exc}", flush=True)
    with open(P["results"] / "exp_09_figures" / "figure_index.json", "w") as f:
        json.dump(index, f, indent=2)
    print(f"[done] {len(index)} figures", flush=True)
    print("STAGE 20 OK", flush=True)


if __name__ == "__main__":
    Path(paths()["results"] / "exp_09_figures").mkdir(parents=True, exist_ok=True)
    main()
