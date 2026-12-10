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
from vssc_sw.v2.deep import SEEDS as DEEP_SEEDS  # noqa: E402
from vssc_sw.v2.plots import PALETTE, annotate_n, save  # noqa: E402

P_LABEL = {p: m["label"] for p, m in PARAMS.items()}
P_UNIT = {p: m["unit"] for p, m in PARAMS.items()}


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
    ts = pd.to_datetime(frames[1]["timestamp"])
    start = pd.Timestamp(ts.iloc[len(ts) // 2])
    stop = start + pd.Timedelta(21, unit="D")
    win = (ts >= start) & (ts < stop)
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
    for ax, p in zip(axes.ravel(), PARAMS, strict=True):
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
    for ax, h in zip(axes, (1, 24), strict=True):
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
    for ax, w in zip(axes, ("6h", "12h", "24h"), strict=True):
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
    levels = [("90pct", 0.90), ("80pct", 0.80)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    rows = []
    for ax, (level, nominal) in zip(axes, levels, strict=True):
        d = df[df["level"] == level]
        width = 0.8 / len(PARAMS)
        for i, p in enumerate(PARAMS):
            s = d[d["param"] == p].set_index("horizon_h").reindex(HORIZONS_T1)
            x = np.arange(len(HORIZONS_T1)) + i * width
            ax.bar(x, s["coverage"], width=width, color=PALETTE[i], label=P_LABEL[p])
            rows.append(pd.DataFrame({"level": level, "nominal": nominal,
                                      "param": p, "horizon_h": HORIZONS_T1,
                                      "coverage": s["coverage"].to_numpy(),
                                      "mean_width": s["mean_width"].to_numpy(),
                                      "under_covered": s["under_covered"].to_numpy()}))
        ax.axhline(nominal, color="#333333", ls="--", lw=0.9)
        ax.set_xticks(np.arange(len(HORIZONS_T1)) + 0.4 - width / 2)
        ax.set_xticklabels([f"+{h} h" for h in HORIZONS_T1])
        ax.set_ylim(0.5, 1.0)
        ax.set_title(f"{int(nominal * 100)} % nominal intervals")
    axes[0].set_ylabel("Empirical coverage")
    axes[0].legend(ncol=2, loc="lower left", fontsize=6.5)
    fig.suptitle("Split-conformal intervals: achieved test coverage", y=1.02)
    fig.tight_layout()
    return save(fig, figdir, "fig10_conformal_coverage",
                pd.concat(rows, ignore_index=True))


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


def fig_cme_arrival(figdir: Path) -> dict:
    f = paths()["results"] / "exp_10_cme_arrival" / "arrival_test.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    order = ["median", "physics", "ridge", "lightgbm"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8),
                             gridspec_kw={"width_ratios": [1.25, 1.0]})
    ax = axes[0]
    x = np.arange(len(order))
    for i, ls in enumerate(("primary", "all")):
        sub = d[d["label_set"] == ls].set_index("model").reindex(order)
        ax.bar(x + i * 0.38, sub["MAE"], 0.36, color=PALETTE[i],
               label="primary (catalog_association)" if ls == "primary" else "all matches")
        ax.errorbar(x + i * 0.38, sub["MAE"],
                    yerr=[sub["MAE"] - sub["ci_low"], sub["ci_high"] - sub["MAE"]],
                    fmt="none", ecolor="#333333", capsize=2, lw=0.8)
    ax.set_xticks(x + 0.19)
    ax.set_xticklabels(order)
    ax.set_ylabel("Test MAE (h)")
    ax.legend(fontsize=6.5)
    ax.set_title("CME transit time: a-priori models")

    ax = axes[1]
    sub = d[(d["label_set"] == "primary") & (d["model"] == "lightgbm")]
    p = pd.read_parquet(paths()["results"] / "exp_10_cme_arrival"
                        / "arrival_primary_lightgbm_test.parquet")
    ax.scatter(p["y_true"], p["y_pred"], s=9, alpha=0.6, color=PALETTE[0],
               edgecolor="none")
    lim = [p[["y_true", "y_pred"]].min().min(), p[["y_true", "y_pred"]].max().max()]
    ax.plot(lim, lim, ls="--", color="#333333", lw=0.9)
    ax.set_xlabel("Observed transit (h)")
    ax.set_ylabel("Predicted transit (h)")
    ax.set_title("LightGBM, primary labels")
    annotate_n(ax, f"n={len(p)}")
    data = d[d["label_set"] == "primary"][["model", "MAE", "ci_low", "ci_high"]]
    return save(fig, figdir, "fig13_cme_arrival", data)


def fig_cme_aware(figdir: Path) -> dict:
    f = paths()["results"] / "exp_11_cme_aware" / "cme_aware_test.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    d = d.sort_values(["param", "horizon_h"])
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    y = np.arange(len(d))
    delta = d["delta_mean"].to_numpy()
    # The whiskers span the observed seed range: [mean - min, max - mean]. They are
    # distances from the bar tip, never signed values, so they cannot go negative.
    # Nine of the twelve tasks were fitted at one seed only (DEC-029 follow-up), so
    # their range is degenerate by construction -- those bars are hatched.
    lo = np.clip((d["delta_mean"] - d["delta_min"]).to_numpy(), 0.0, None)
    hi = np.clip((d["delta_max"] - d["delta_mean"]).to_numpy(), 0.0, None)
    multi = d["n_seeds"].to_numpy() > 1
    colors = [PALETTE[1] if v > 0 else PALETTE[0] for v in delta]
    bars = ax.barh(y, delta, color=colors, height=0.6)
    for b, m in zip(bars, multi, strict=True):
        if not m:
            b.set_hatch("////")
            b.set_alpha(0.6)
    ax.errorbar(delta, y, xerr=[lo, hi], fmt="none", ecolor="#333333", capsize=2, lw=0.8)
    ax.axvline(0, color="#333333", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{P_LABEL[r['param']]} +{int(r['horizon_h'])} h"
                        for _, r in d.iterrows()], fontsize=7)
    ax.set_xlabel("MAE(OMNI + CME) - MAE(OMNI)  [negative = CME features help]")
    ax.set_title("CME-aware forecasting: paired difference, with seed range")
    ax.text(0.99, 0.02, "hatched = single seed (no seed sweep)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6, color="#555555")
    return save(fig, figdir, "fig14_cme_aware", d)


def fig_regime_skill(figdir: Path) -> dict:
    f = paths()["results"] / "exp_13_extreme_events" / "regime_skill.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    regimes = ["quiet", "disturbed", "storm"]
    hs = sorted(d["horizon_h"].unique())
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    w = 0.8 / len(regimes)
    for i, reg in enumerate(regimes):
        sub = d[d["regime"] == reg].set_index("horizon_h").reindex(hs)
        ax.bar(np.arange(len(hs)) + i * w, sub["skill_vs_persistence"], w,
               color=PALETTE[i], label=reg)
    ax.axhline(0, color="#333333", lw=0.9)
    ax.set_xticks(np.arange(len(hs)) + 0.4 - w / 2)
    ax.set_xticklabels([f"+{h} h" for h in hs])
    ax.set_ylabel("Skill vs persistence")
    ax.legend(ncol=3, loc="lower left")
    ax.set_title("Vsw skill by activity regime (target-defined)")
    return save(fig, figdir, "fig15_regime_skill",
                d[d["regime"] != "all"][["horizon_h", "regime", "n",
                                         "skill_vs_persistence", "mae_model"]])


def fig_seed_robustness(figdir: Path) -> dict:
    f = paths()["results"] / "exp_12_seed_robustness" / "seed_robustness.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    d = d[d["param"] == "flow_speed_kms"].sort_values("horizon_h")
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    x = np.arange(len(d))
    ax.plot(x, d["mae_mean"], "o-", color=PALETTE[0], lw=1.1, ms=4, label="mean of 3 seeds")
    ax.errorbar(x, d["mae_mean"],
                yerr=[d["mae_mean"] - d["mae_min"], d["mae_max"] - d["mae_mean"]],
                fmt="none", ecolor=PALETTE[0], capsize=2, lw=0.8)
    ax.plot(x, d["mae_max"] - d["mae_min"], "s--", color=PALETTE[2], ms=3,
            lw=0.9, label="spread (max - min)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"+{int(h)} h" for h in d["horizon_h"]])
    ax.set_ylabel("Test MAE (km/s)")
    ax.set_title("Seed robustness of the selected Vsw models (seeds 42/7/2024)")
    ax.legend(fontsize=7)
    return save(fig, figdir, "fig16_seed_robustness",
                d[["horizon_h", "model_label", "mae_min", "mae_mean", "mae_max",
                   "mae_spread", "skill_positive_all_seeds"]])


def fig_feature_ablation(figdir: Path) -> dict:
    f = paths()["results"] / "exp_15_feature_ablation" / "feature_ablation.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    fams = ["instantaneous", "lag", "rolling", "calendar"]
    hs = sorted(d["horizon_h"].unique())
    agg = (d.groupby(["horizon_h", "family_removed"])["delta_test"]
             .agg(["mean", "min", "max"]).reset_index())
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    w = 0.8 / len(fams)
    for i, fam_name in enumerate(fams):
        sub = agg[agg["family_removed"] == fam_name].set_index("horizon_h").reindex(hs)
        x = np.arange(len(hs)) + i * w
        ax.bar(x, sub["mean"], w * 0.92, color=PALETTE[i], label=fam_name)
        ax.errorbar(x, sub["mean"], yerr=[sub["mean"] - sub["min"], sub["max"] - sub["mean"]],
                    fmt="none", ecolor="#333333", capsize=1.6, lw=0.7)
    ax.axhline(0, color="#333333", lw=0.9)
    vals = pd.concat([agg["mean"], agg["min"], agg["max"]])
    lo, hi = float(vals.min()), float(vals.max())
    pad = 0.12 * (hi - lo + 1e-9)
    ax.set_ylim(lo - pad, hi + 2.2 * pad)  # room for the legend above the tallest bar
    ax.set_xticks(np.arange(len(hs)) + 0.4 - w / 2)
    ax.set_xticklabels([f"+{h} h" for h in hs])
    ax.set_ylabel("dMAE when the family is removed (km/s)")
    ax.set_title("Which causal feature family carries the Vsw skill?")
    ax.legend(ncol=4, fontsize=7, loc="upper left", frameon=False)
    ax.text(0.005, 0.02, "positive = family carried skill; whiskers = seed range",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6, color="#555555")
    data = agg.rename(columns={"mean": "delta_mean_test", "min": "delta_min_test",
                               "max": "delta_max_test"})
    return save(fig, figdir, "fig17_feature_ablation", data)


def fig_selection_sensitivity(figdir: Path) -> dict:
    f = paths()["results"] / "exp_16_selection_sensitivity" / "selection_sensitivity.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    # relative penalty of the runner-up, so km/s, nT and cm-3 are comparable on one axis
    d = d.copy()
    d["rel"] = 100.0 * d["delta_mae"] / d["mae_selected_common"]
    d["rel_lo"] = 100.0 * d["ci_low"] / d["mae_selected_common"]
    d["rel_hi"] = 100.0 * d["ci_high"] / d["mae_selected_common"]
    d["label"] = (d["param"].map(P_LABEL).fillna(d["param"]) + " +"
                  + d["horizon_h"].astype(int).astype(str) + " h")
    flag = d["val_ranking_changed_by_fair_rows"].astype(str).str.lower().eq("true")
    d.loc[flag, "label"] += " *"
    d = d.sort_values("rel")

    decisive = d["decisive"].astype(str).str.lower().eq("true")
    y = np.arange(len(d))
    colours = [PALETTE[0] if v else "#bbbbbb" for v in decisive]
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    ax.barh(y, d["rel"], color=colours, height=0.68)
    ax.errorbar(d["rel"], y, xerr=[d["rel"] - d["rel_lo"], d["rel_hi"] - d["rel"]],
                fmt="none", ecolor="#333333", capsize=1.6, lw=0.7)
    ax.axvline(0, color="#333333", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(d["label"], fontsize=7)
    ax.set_xlabel("runner-up vs selected test MAE on shared rows (%)")
    ax.set_title("How decisive was the validation-based model choice?")
    fig.subplots_adjust(left=0.21, right=0.97, top=0.92, bottom=0.13)
    fig.text(0.5, 0.015,
             "positive = the selected model was right; blue = the 95 % CI excludes 0; "
             "* = the fair-row ranking would have picked a different model",
             ha="center", va="bottom", fontsize=6, color="#555555")
    cols = ["param", "horizon_h", "selected_model", "runner_up_model", "delta_mae",
            "ci_low", "ci_high", "decisive", "mae_selected_common",
            "selected_test_rank_common", "val_ranking_changed_by_fair_rows", "rel"]
    return save(fig, figdir, "fig18_selection_sensitivity", d[cols])


def fig_cdaw_donki(figdir: Path) -> dict:
    """DEC-041 cross-check: coverage per year, speed agreement, timing offset."""
    root = paths()["results"] / "exp_18_cdaw_donki"
    cj = root / "crosscheck.json"
    if not cj.exists():
        return {}
    x = _load_json(cj)
    cov = pd.read_csv(root / "annual_coverage.csv")
    m = pd.read_csv(root / "matched_pairs.csv")
    if m.empty:
        return {}
    tol = float(x["design"]["primary_tolerance_h"])
    dt = np.abs(m["dt_h"].to_numpy(dtype=float))
    sp = x["speed"]

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.3))
    ax = axes[0]
    ax.plot(cov["year"], cov["cdaw"], color=PALETTE[0], lw=1.2, label="CDAW")
    ax.plot(cov["year"], cov["donki"], color=PALETTE[1], lw=1.2, label="DONKI")
    ax.plot(cov["year"], cov["matched"], color=PALETTE[4], lw=1.2,
            label=f"matched (±{tol:g} h)")
    ax.set_xlabel("Year")
    ax.set_ylabel("CME records / year")
    ax.set_title("(a) catalogue coverage", fontsize=9)
    ax.legend(fontsize=6, frameon=False)

    ax = axes[1]
    hi = float(np.nanpercentile(np.r_[m["cdaw_speed"], m["donki_speed"]], 99.0))
    ax.scatter(m["cdaw_speed"], m["donki_speed"], s=4, alpha=0.3,
               color=PALETTE[0], lw=0)
    ax.plot([0, hi], [0, hi], color="#333333", lw=0.8, ls="--")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("CDAW linear speed (km/s)")
    ax.set_ylabel("DONKI speed (km/s)")
    ax.set_title("(b) matched speeds", fontsize=9)
    ax.text(0.03, 0.97, f"median |Δv| {sp['median_abs_diff_kms']:.0f} km/s\n"
            f"ρ {sp['spearman_rho']:.2f}, {100 * sp['frac_within_20pct']:.0f} % "
            f"within ±20 %", transform=ax.transAxes, va="top", ha="left",
            fontsize=6, color="#444444",
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc", "lw": 0.5})

    ax = axes[2]
    d = np.sort(dt)
    ax.plot(d, np.arange(1, len(d) + 1) / len(d), color=PALETTE[2], lw=1.3)
    ax.axvline(tol, color="#333333", lw=0.8, ls="--")
    ax.set_xlabel("|observation - start| (h)")
    ax.set_ylabel("ECDF")
    ax.set_title("(c) matching offset", fontsize=9)
    ax.text(0.55, 0.06, f"median {x['dt_hours']['median']:.2f} h\n"
            f"p90 {x['dt_hours']['p90']:.2f} h", transform=ax.transAxes,
            fontsize=6, color="#444444")
    fig.suptitle("CDAW ↔ DONKI cross-check: two catalogues of the same phenomenon",
                 fontsize=10)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.86, bottom=0.16, wspace=0.32)

    # exact plotted points, long format: every panel's data is in one tidy table
    rows = [{"panel": "a", "series": s, "x": r["year"], "y": r[s]}
            for _, r in cov.iterrows()
            for s in ("cdaw", "donki", "matched")]
    rows += [{"panel": "b", "series": "speed", "x": r["cdaw_speed"],
              "y": r["donki_speed"]} for _, r in m.iterrows()]
    d_sorted = np.sort(dt)
    rows += [{"panel": "c", "series": "dt_cdf", "x": v,
              "y": (i + 1) / len(d_sorted)}
             for i, v in enumerate(d_sorted)]
    return save(fig, figdir, "fig19_cdaw_donki", pd.DataFrame(rows))


def fig_deep_comparison(figdir: Path) -> dict:
    """DEC-040: deep vs selected tree per task, and the multimodal ablation."""
    root = paths()["results"] / "exp_19_deep"
    cj = root / "deep_comparisons.csv"
    if not cj.exists():
        return {}
    tab = pd.read_csv(cj)
    if tab.empty:
        return {}
    t = tab[(tab["comparison"] == "deep_vs_tree") & (tab["seed"] == 42)].copy()
    mm = tab[tab["comparison"] == "multimodal_vs_base"].copy()
    t["label"] = [f"{P_LABEL[p]} +{int(h)} h"
                  for p, h in zip(t["param"], t["horizon_h"], strict=True)]
    # short horizon first, then parameter order as in the selected table
    order = {f"{p}+{h}": i for i, (p, h) in
             enumerate((p, h) for p in P_LABEL for h in HORIZONS_T1)}
    t["_k"] = [order.get(f"{p}+{int(h)}", 99) for p, h in
               zip(t["param"], t["horizon_h"], strict=True)]
    t = t.sort_values("_k")
    y = np.arange(len(t))
    cols = [PALETTE[0] if c else "#bbbbbb" for c in t["significant"].astype(bool)]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.4))
    ax = axes[0]
    ax.barh(y, t["delta_mae"], color=cols, height=0.68)
    ax.errorbar(t["delta_mae"], y,
                xerr=[np.maximum(t["delta_mae"] - t["ci_low"], 0.0),
                      np.maximum(t["ci_high"] - t["delta_mae"], 0.0)],
                fmt="none", ecolor="#333333", capsize=1.5, lw=0.7)
    ax.axvline(0, color="#333333", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(t["label"], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("MAE(deep) − MAE(selected tree) — negative favours deep")
    ax.set_title(f"(a) {len(t)} tasks, selected architecture, seed 42", fontsize=9)
    n_sig = int(t["significant"].sum())
    ax.text(0.02, 0.02, f"95 % paired block bootstrap excludes 0 in "
            f"{n_sig}/{len(t)} tasks", transform=ax.transAxes, fontsize=6,
            color="#444444",
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc", "lw": 0.5})

    ax = axes[1]
    hs = sorted(mm["horizon_h"].unique())
    for j, h in enumerate(hs):
        sub = mm[mm["horizon_h"] == h]
        ax.errorbar([j + (s - 1) * 0.22 for s in
                     range(1, len(sub) + 1)],
                    sub["delta_mae"],
                    yerr=[sub["delta_mae"] - sub["ci_low"],
                          sub["ci_high"] - sub["delta_mae"]],
                    fmt="o", ms=4, lw=0.8, capsize=2,
                    color=PALETTE[3] if sub["significant"].any() else "#bbbbbb",
                    label="significant" if j == 0 else None)
    ax.axhline(0, color="#333333", lw=1.0)
    ax.set_xticks(range(len(hs)))
    ax.set_xticklabels([f"+{int(h)} h" for h in hs])
    ax.set_ylabel("MAE(multimodal) − MAE(base)")
    ax.set_title("(b) cycle-removed AIA added (3 seeds each)", fontsize=9)
    ax.legend(fontsize=6, frameon=False)
    # the title states what the table says: wins are counted, never assumed.
    # The gate is the all-seed one from DEC-040(e), so all three seeds of a task
    # must have a CI excluding 0 in favour of deep.
    d_all = tab[tab["comparison"] == "deep_vs_tree"]
    wins = 0
    for _, g in d_all.groupby(["param", "horizon_h"]):
        wins += int(len(g) == len(DEEP_SEEDS)
                    and bool((g["significant"].astype(bool)
                              & (g["ci_high"] < 0)).all()))
    verdict = ("the deep models take the lead in every task" if wins == len(t)
               else "the trees keep the lead" if wins == 0
               else f"the deep models win {wins} of {len(t)} tasks")
    fig.suptitle(f"Pre-registered deep stage (DEC-040): {verdict}",
                 fontsize=10)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.90, bottom=0.10, wspace=0.24)
    return save(fig, figdir, "fig20_deep", tab)


def fig_multimodal(figdir: Path) -> dict:
    """Paired MAE difference for the thin multimodal arm (stage 47, DEC-073).

    One point per (cell, form) with the 95 % moving-block bootstrap interval, so a
    reader can see both the sign and the uncertainty of the image-block effect on
    the two frozen model families.
    """
    f = paths()["results"] / "exp_34_multimodal_thin" / "cells.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    d["label"] = d["cell"].str.replace("_", " ", regex=False)
    order = d["label"].drop_duplicates().tolist()
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    y = np.arange(len(order))
    for form, color, off in (("ridge", PALETTE[0], -0.17),
                             ("lightgbm", PALETTE[1], 0.17)):
        sub = d[d["form"] == form].set_index("label").reindex(order)
        delta = sub["paired_delta"].to_numpy(dtype=float)
        lo = np.clip(delta - sub["ci_low"].to_numpy(dtype=float), 0.0, None)
        hi = np.clip(sub["ci_high"].to_numpy(dtype=float) - delta, 0.0, None)
        ax.errorbar(delta, y + off, xerr=[lo, hi], fmt="o", ms=3.2, lw=0.8,
                    color=color, label=form, capsize=2)
    ax.axvline(0.0, color="#333333", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("MAE(OMNI) - MAE(OMNI + AIA)  [positive = imagery helps]")
    ax.set_title("Thin multimodal: paired difference on identical rows")
    ax.legend(fontsize=7, loc="lower right")
    return save(fig, figdir, "fig21_multimodal", d)


PARAM_ORDER = ("flow_speed_kms", "proton_density_cm3",
               "b_field_mag_avg_nt", "bz_gsm_nt")


def fig_parity_all(figdir: Path, pred: Path) -> dict:
    """Parity for all four parameters at +1 h and +24 h (DEC-077).

    Figure 5 shows Vsw only. This one repeats the same parity check for every
    parameter so the reader can see the forecast spread that the 20-cell table
    summarises numerically, including Bz, where the scatter is widest.
    """
    sel = _selected()
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.8))
    rows = []
    for ax, param in zip(axes.ravel(), PARAM_ORDER, strict=True):
        for i, h in enumerate((1, 24)):
            p = _sel_pred(pred, sel, param, h)
            if not p.exists():
                continue
            df = pd.read_parquet(p)
            ax.scatter(df["y_true"], df["y_pred"], s=1.0, alpha=0.10,
                       color=PALETTE[i], edgecolors="none", rasterized=True,
                       label=f"+{h} h")
            mae = float(np.mean(np.abs(df["y_true"] - df["y_pred"])))
            ax.text(0.03, 0.96 - 0.11 * i,
                    f"+{h} h  MAE {mae:.2f} {P_UNIT[param]}",
                    transform=ax.transAxes, fontsize=6.2, color=PALETTE[i],
                    va="top")
            rows.append({"param": param, "horizon_h": h,
                         "y_true": df["y_true"].to_numpy(),
                         "y_pred": df["y_pred"].to_numpy()})
        lim = [min(r["y_true"].min() for r in rows if r["param"] == param),
               max(r["y_true"].max() for r in rows if r["param"] == param)]
        ax.plot(lim, lim, color="#333333", lw=0.8)
        ax.set_title(P_LABEL[param], fontsize=8)
        ax.set_xlabel(f"Observed ({P_UNIT[param]})", fontsize=7)
        ax.set_ylabel(f"Forecast ({P_UNIT[param]})", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=6, loc="lower right", markerscale=2)
    fig.suptitle("Forecast–observation parity, all four parameters, test period",
                 y=1.0, fontsize=9)
    fig.tight_layout()
    data = pd.concat([pd.DataFrame(r) for r in rows], ignore_index=True)
    return save(fig, figdir, "fig22_parity_all_params", data)


def fig_residuals_all(figdir: Path, pred: Path) -> dict:
    """Error distributions for all four parameters at +1, +6 and +24 h (DEC-077).

    Each panel keeps its own unit and its own symmetric range (the 99.5th
    percentile of |error|), so the panels are not visually comparable in width
    but each is readable on the scale of its own parameter.
    """
    sel = _selected()
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.4))
    rows = []
    for ax, param in zip(axes.ravel(), PARAM_ORDER, strict=True):
        curves = []
        for h in (1, 6, 24):
            p = _sel_pred(pred, sel, param, h)
            if not p.exists():
                continue
            df = pd.read_parquet(p)
            r = (df["y_pred"] - df["y_true"]).to_numpy(dtype=float)
            curves.append((h, r))
            rows.append(pd.DataFrame({"param": param, "horizon_h": h,
                                      "residual": r}))
        if not curves:
            continue
        lim = float(np.percentile(np.abs(np.concatenate([c[1] for c in curves])),
                                  99.5))
        for i, (h, r) in enumerate(curves):
            ax.hist(r, bins=100, range=(-lim, lim), histtype="step", lw=1.0,
                    color=PALETTE[i], label=f"+{h} h  (sd {r.std():.2f})")
        ax.set_xlabel(f"Forecast error ({P_UNIT[param]})", fontsize=7)
        ax.set_ylabel("Count", fontsize=7)
        ax.set_title(P_LABEL[param], fontsize=8)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=6)
    fig.suptitle("Residual distributions, all four parameters, test period",
                 y=1.0, fontsize=9)
    fig.tight_layout()
    data = pd.concat([pd.DataFrame(r) for r in rows], ignore_index=True)
    return save(fig, figdir, "fig23_residuals_all_params", data)


def _paired_forest(figdir: Path, csv_rel: str, name: str, title: str,
                   xlabel: str) -> dict:
    """Paired-delta forest plot from a probe cells.csv (fig21 format, DEC-084)."""
    f = paths()["results"] / csv_rel
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    d["label"] = d["cell"].str.replace("_", " ", regex=False)
    order = d["label"].drop_duplicates().tolist()
    forms = list(dict.fromkeys(d["form"].tolist()))
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    y = np.arange(len(order))
    n = len(forms)
    for i, form in enumerate(forms):
        off = (i - (n - 1) / 2) * 0.34 if n > 1 else 0.0
        sub = d[d["form"] == form].set_index("label").reindex(order)
        delta = sub["paired_delta"].to_numpy(dtype=float)
        lo = np.clip(delta - sub["ci_low"].to_numpy(dtype=float), 0.0, None)
        hi = np.clip(sub["ci_high"].to_numpy(dtype=float) - delta, 0.0, None)
        ax.errorbar(delta, y + off, xerr=[lo, hi], fmt="o", ms=3.2, lw=0.8,
                    color=PALETTE[i % len(PALETTE)], label=form, capsize=2)
    ax.axvline(0.0, color="#333333", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(fontsize=7, loc="lower right")
    return save(fig, figdir, name, d)


def fig_rate_features(figdir: Path) -> dict:
    """Paired effect of the rate block (stage 49, DEC-078/079)."""
    return _paired_forest(
        figdir, "exp_36_rate_of_change/cells.csv", "fig24_rate_features",
        "Rate-of-change features: paired difference on identical rows",
        "MAE(base) - MAE(base + rates)  [positive = rates help]")


def fig_capacity_probe(figdir: Path) -> dict:
    """Paired effect of tripled boosting rounds (stage 50, DEC-080/081)."""
    return _paired_forest(
        figdir, "exp_37_capacity_probe/cells.csv", "fig25_capacity_probe",
        "Tripled boosting rounds: paired difference on identical rows",
        "MAE(frozen rounds) - MAE(3x rounds)  [positive = more rounds help]")


def fig_unreachable_attempt(figdir: Path) -> dict:
    """Best validation improvement per unreachable cell (stage 51, DEC-082/083)."""
    f = paths()["results"] / "exp_38_unreachable_attempt" / "summary.json"
    if not f.exists():
        return {}
    s = json.loads(f.read_text(encoding="utf-8"))
    rows = [{"cell": k, "best_candidate": c["best_candidate"],
             "best_improvement_pct": float(c["best_improvement_pct"]),
             "promising": bool(c["promising"])}
            for k, c in s["cells"].items()]
    d = pd.DataFrame(rows).sort_values("best_improvement_pct")
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    colors = [PALETTE[2] if p else PALETTE[0] for p in d["promising"]]
    ax.barh(d["cell"].str.replace("_", " "), d["best_improvement_pct"], color=colors)
    ax.axvline(2.0, color="#333333", lw=1.0, ls="--",
               label="promising threshold (+2 %)")
    ax.axvline(0.0, color="#333333", lw=0.9)
    ax.set_xlabel("Best candidate validation MAE improvement vs frozen-form baseline (%)")
    ax.set_title("Unreachable-cells attempt: best validation gain per cell (stage 51)")
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=7)
    return save(fig, figdir, "fig26_unreachable_attempt", d)


def fig_methodology(figdir: Path) -> dict:
    """Methodology diagram (DEC-087): sources -> causal features -> split -> models."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    boxes = [
        (0.2, 2.0, "OMNI hourly L1\n140,496 rows", PALETTE[0]),
        (0.2, 1.05, "SDO/AIA 193+211\n5,625 daily frames", PALETTE[3]),
        (0.2, 0.1, "CDAW/DONKI CME\n42,342 events", PALETTE[2]),
        (3.1, 1.05, "64 causal features\n(inst. + lags + rolls)", PALETTE[1]),
        (5.6, 1.05, "Frozen split\ntrain/val/test (embargo)", PALETTE[1]),
        (8.1, 1.85, "Trees + deep\n(selection on val)", PALETTE[4]),
        (8.1, 0.35, "Paired evaluation\nclaims + decisions", PALETTE[4]),
    ]
    for x, y, txt, col in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 2.3, 0.8, boxstyle="round,pad=0.06",
                                    fc=col, ec="none", alpha=0.85))
        ax.text(x + 1.15, y + 0.4, txt, ha="center", va="center", fontsize=7,
                color="white")
    arrows = [((2.5, 2.4), (3.1, 1.8)), ((2.5, 1.45), (3.1, 1.45)),
              ((2.5, 0.5), (3.1, 1.2)), ((5.4, 1.45), (5.6, 1.45)),
              ((7.9, 1.7), (8.1, 2.1)), ((7.9, 1.25), (8.1, 0.75))]
    for (x1, y1), (x2, y2) in arrows:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                                     mutation_scale=12, color="#333333"))
    ax.set_title("Methodology: causal inputs, frozen split, validation selection",
                 fontsize=9)
    fig.tight_layout()
    data = pd.DataFrame([{"node": txt.replace("\n", " ")} for _, _, txt, _ in boxes])
    return save(fig, figdir, "fig27_methodology", data)


def fig_omni_missingness(figdir: Path) -> dict:
    """Monthly OMNI missingness per core variable (DEC-087)."""
    omni = load_omni()
    cols = ["flow_speed_kms", "proton_density_cm3", "b_field_mag_avg_nt", "bz_gsm_nt"]
    monthly = omni.set_index("timestamp_utc")[cols].resample("MS").apply(
        lambda s: s.isna().mean() * 100)
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    for i, c in enumerate(cols):
        ax.plot(monthly.index, monthly[c], lw=1.0, color=PALETTE[i],
                label=P_LABEL[c])
    ax.set_ylabel("Missing (%)")
    ax.set_xlabel("Month")
    ax.set_title("OMNI hourly missingness by month (core variables)")
    ax.legend(fontsize=7)
    return save(fig, figdir, "fig28_omni_missingness",
                monthly.reset_index().melt(id_vars="timestamp_utc",
                                           var_name="variable", value_name="missing_pct"))


def fig_aia_examples(figdir: Path) -> dict:
    """Example cached AIA frames, both channels, two dates (DEC-087)."""
    z = np.load(paths()["processed"] / "aia_images_64.npz")
    dates = pd.to_datetime(z["dates"])
    pick = [str(d.date()) for d in pd.to_datetime(["2010-05-23", "2018-11-24"])]
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.2))
    for ri, ds in enumerate(pick):
        i = int(np.where(dates == pd.Timestamp(ds))[0][0])
        for ci, ch in enumerate(z["channels"].tolist()):
            img = z["pixels"][i, ci].astype(float)
            ax = axes[ri, ci]
            ax.imshow(np.log1p(np.clip(img, 0, None)), cmap="inferno")
            ax.set_title(f"{ds}  {ch} A", fontsize=8)
            ax.axis("off")
            rows.append(pd.DataFrame({"date": ds, "channel": int(ch),
                                      "row": np.repeat(np.arange(64), 64),
                                      "col": np.tile(np.arange(64), 64),
                                      "value": img.ravel()}))
    fig.suptitle("SDO/AIA daily cache examples (64x64 block means, log1p display)")
    fig.tight_layout()
    return save(fig, figdir, "fig29_aia_examples", pd.concat(rows, ignore_index=True))


def fig_cme_distribution(figdir: Path) -> dict:
    """CDAW catalogue speed/width distributions (DEC-087)."""
    cat = pd.read_parquet(paths()["cme_dir"] / "cme_catalog.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    axes[0].hist(cat["linear_speed_kms"].dropna(), bins=60, color=PALETTE[0])
    axes[0].set_xlabel("Linear speed (km/s)")
    axes[0].set_ylabel("CMEs")
    axes[0].set_title("CDAW linear speed")
    axes[1].hist(cat["width_deg"].dropna(), bins=60, color=PALETTE[1])
    axes[1].set_xlabel("Angular width (deg)")
    axes[1].set_title("CDAW angular width")
    fig.tight_layout()
    data = cat[["linear_speed_kms", "width_deg"]].copy()
    return save(fig, figdir, "fig30_cme_distribution", data)


def fig_error_by_year(figdir: Path) -> dict:
    """Vsw +24h committed-model test MAE by year (DEC-087; Phase-8 slice)."""
    pred = paths()["results"] / "predictions/v2/random_forest_res_flow_speed_kms_24h_test.parquet"
    if not pred.exists():
        return {}
    df = pd.read_parquet(pred)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["year"] = df["timestamp"].dt.year
    df["abs_err"] = np.abs(df.y_true - df.y_pred)
    g = df.groupby("year")["abs_err"].agg(["mean", "count"]).reset_index()
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.bar(g["year"].astype(str), g["mean"], color=PALETTE[0])
    ax.set_ylabel("MAE (km/s)")
    ax.set_xlabel("Year (test period)")
    ax.set_title("Vsw +24 h committed-model MAE by year")
    annotate_n(ax, f"n={int(g['count'].sum()):,}")
    return save(fig, figdir, "fig31_error_by_year", g.rename(
        columns={"mean": "mae_kms", "count": "n"}))


def fig_coronagraph_coverage(figdir: Path) -> dict:
    """Monthly coronagraph frame counts with frozen test start (DEC-087)."""
    cf = paths()["processed"] / "coronagraph_features.parquet"
    if not cf.exists():
        return {}
    feats = pd.read_parquet(cf)
    tcol = [c for c in feats.columns if "time" in c.lower()][0]
    times = pd.Series(pd.to_datetime(feats[tcol], utc=True))
    monthly = times.dt.to_period("M").value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.plot(monthly.index.to_timestamp(), monthly.values, color=PALETTE[2], lw=1.0)
    ax.axvline(pd.Timestamp("2020-01-01", tz="UTC"), color="#333333", ls="--",
               label="frozen test period starts (2020-01-01)")
    ax.set_ylabel("Frames / month")
    ax.set_xlabel("Month")
    ax.set_title("LASCO C2 browse frames held: coverage ends 2020-10-07 "
                 "(0/89 test events covered)")
    ax.legend(fontsize=7)
    data = pd.DataFrame({"month": monthly.index.astype(str),
                         "frames": monthly.to_numpy()})
    return save(fig, figdir, "fig32_coronagraph_coverage", data)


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
               lambda: fig_solar_cycle(figdir),
               lambda: fig_cme_arrival(figdir),
               lambda: fig_cme_aware(figdir),
               lambda: fig_regime_skill(figdir),
               lambda: fig_seed_robustness(figdir),
               lambda: fig_feature_ablation(figdir),
               lambda: fig_selection_sensitivity(figdir),
               lambda: fig_cdaw_donki(figdir),
               lambda: fig_deep_comparison(figdir),
               lambda: fig_multimodal(figdir),
               lambda: fig_parity_all(figdir, pred),
               lambda: fig_residuals_all(figdir, pred),
               lambda: fig_rate_features(figdir),
               lambda: fig_capacity_probe(figdir),
               lambda: fig_unreachable_attempt(figdir),
               lambda: fig_methodology(figdir),
               lambda: fig_omni_missingness(figdir),
               lambda: fig_aia_examples(figdir),
               lambda: fig_cme_distribution(figdir),
               lambda: fig_error_by_year(figdir),
               lambda: fig_coronagraph_coverage(figdir)):
        try:
            rec = fn()
            if rec:
                index.append(rec)
                print(f"[figure] {rec['name']}", flush=True)
        except Exception as exc:
            print(f"[figure] FAILED {fn}: {type(exc).__name__}: {exc}", flush=True)
    with open(P["results"] / "exp_09_figures" / "figure_index.json", "w",
              encoding="utf-8") as f:
        json.dump(index, f, indent=2)
    print(f"[done] {len(index)} figures", flush=True)
    print("STAGE 20 OK", flush=True)


if __name__ == "__main__":
    Path(paths()["results"] / "exp_09_figures").mkdir(parents=True, exist_ok=True)
    main()
