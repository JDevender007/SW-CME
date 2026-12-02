"""Stage 08: generate all scientific figures (PNG 300 dpi + PDF) from saved artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vssc_sw.config import paths

H = (1, 3, 6)
TREE = ("random_forest", "xgboost", "lightgbm")
LABELS = {"random_forest": "Random Forest", "xgboost": "XGBoost", "lightgbm": "LightGBM",
          "gru": "GRU", "tcn": "TCN", "ensemble": "Ensemble RF+XGB", "persistence": "Persistence"}


def save(fig, name: str):
    P = paths()["figures"]
    fig.savefig(P / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(P / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {name}")


def loadj(name: str) -> dict:
    with open(paths()["metrics"] / name) as f:
        return json.load(f)


def fig_mae_comparison():
    models = list(TREE) + ["gru", "tcn", "ensemble"]
    data = {m: [] for m in models}
    pers = []
    for h in H:
        pers.append(loadj(f"persistence_{h}h_metrics.json")["test"]["MAE"])
        for m in models:
            try:
                data[m].append(loadj(f"{m}_{h}h_metrics.json")["splits"]["test"]["MAE"]
                               if m not in ("ensemble",) else loadj(f"{m}_{h}h_metrics.json")["test"]["MAE"])
            except FileNotFoundError:
                data[m].append(np.nan)
    x = np.arange(len(H))
    w = 0.12
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, m in enumerate(models):
        ax.bar(x + (i - len(models) / 2) * w + w / 2, data[m], w, label=LABELS[m])
    ax.plot(x, pers, "k--o", label="Persistence", linewidth=2)
    ax.set_xticks(x, [f"{h} h ahead" for h in H])
    ax.set_ylabel("Test MAE (km/s)")
    ax.set_title("Dataset A — Solar wind speed forecast error by model and horizon")
    ax.legend(fontsize=8, ncol=4)
    ax.grid(alpha=0.3, axis="y")
    save(fig, "fig01_mae_comparison")


def fig_r2_by_horizon():
    models = list(TREE) + ["gru", "tcn"]
    fig, ax = plt.subplots(figsize=(7, 5))
    for m in models:
        ys = []
        for h in H:
            try:
                rec = loadj(f"{m}_{h}h_metrics.json")
                ys.append((rec["splits"] or rec).get("test", {})["R2"])
            except Exception:
                ys.append(np.nan)
        ax.plot(H, ys, "o-", label=LABELS[m])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(H)
    ax.set_xlabel("Forecast horizon (hours)")
    ax.set_ylabel("Test R²")
    ax.set_title("Dataset A — Explained variance by horizon")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, "fig02_r2_by_horizon")


def fig_skill():
    models = list(TREE) + ["ensemble"]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(H))
    w = 0.18
    for i, m in enumerate(models):
        sk = []
        for h in H:
            pers = loadj(f"persistence_{h}h_metrics.json")["test"]["MAE"]
            rec = loadj(f"{m}_{h}h_metrics.json")
            mae_t = (rec["splits"] if "splits" in rec else rec)["test"]["MAE"]
            sk.append(100 * (1 - mae_t / pers))
        ax.bar(x + (i - 1.5) * w, sk, w, label=LABELS[m])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, [f"{h} h" for h in H])
    ax.set_ylabel("Skill vs persistence (%)")
    ax.set_title("Dataset A — Forecast skill relative to persistence baseline")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    save(fig, "fig03_skill_vs_persistence")


def fig_ensemble():
    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(H))
    w = 0.2
    ens = [loadj(f"ensemble_{h}h_metrics.json")["test"]["MAE"] for h in H]
    rf = [loadj(f"random_forest_{h}h_metrics.json")["splits"]["test"]["MAE"] for h in H]
    xgb = [loadj(f"xgboost_{h}h_metrics.json")["splits"]["test"]["MAE"] for h in H]
    pers = [loadj(f"persistence_{h}h_metrics.json")["test"]["MAE"] for h in H]
    ax.bar(x - 1.5 * w, rf, w, label="RF")
    ax.bar(x - 0.5 * w, xgb, w, label="XGB")
    ax.bar(x + 0.5 * w, ens, w, label="Ensemble")
    ax.bar(x + 1.5 * w, pers, w, label="Persistence")
    ax.set_xticks(x, [f"{h} h" for h in H])
    ax.set_ylabel("Test MAE (km/s)")
    ax.set_title("Ensemble vs members vs persistence")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    save(fig, "fig04_ensemble_vs_members")


def fig_abc():
    comp = loadj("dataset_comparison.json")
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(H))
    w = 0.2
    for i, (k, lab) in enumerate((("A_RF_MAE", "A: OMNI-only"), ("B_RF_MAE", "B: AIA-only"),
                                  ("C_RF_MAE", "C: OMNI+AIA (delay)"))):
        ys = [comp[f"horizon_{h}h"][k] for h in H]
        ax.bar(x + (i - 1) * w, ys, w, label=lab)
    pers = [loadj(f"persistence_{h}h_metrics.json")["test"]["MAE"] for h in H]
    ax.plot(x, pers, "k--o", label="Persistence", lw=2)
    ax.set_xticks(x, [f"{h} h" for h in H])
    ax.set_ylabel("Test MAE on common rows (km/s)")
    ax.set_title(f"A vs B vs C — identical test rows (n={comp['horizon_1h']['n_common']})")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    save(fig, "fig05_omni_vs_aia_vs_multimodal")


def fig_delay_ablation():
    comp = loadj("dataset_comparison.json")
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(H))
    w = 0.2
    for i, (k, lab) in enumerate((("B_RF_MAE", "B: AIA-only"),
                                  ("Cnaive_RF_MAE", "C: tau=0 (naive)"),
                                  ("C_RF_MAE", "C: tau=propagation delay"))):
        ys = [comp[f"horizon_{h}h"][k] for h in H]
        ax.bar(x + (i - 1) * w, ys, w, label=lab)
    ax.set_xticks(x, [f"{h} h" for h in H])
    ax.set_ylabel("Test MAE on common rows (km/s)")
    ax.set_title("Propagation-delay alignment ablation (Dataset C)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    save(fig, "fig06_delay_ablation")


def fig_conformal():
    uc = loadj("uncertainty_conformal.json")
    tags = [t for t in uc if t.startswith(("random_forest", "xgboost", "ensemble", "persistence"))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    xs = np.arange(len(tags))
    cov = [uc[t]["test_coverage"] for t in tags]
    axes[0].bar(xs, cov, color="steelblue")
    axes[0].axhline(0.9, color="r", ls="--", label="nominal 90%")
    axes[0].set_xticks(xs, tags, rotation=45, ha="right", fontsize=7)
    axes[0].set_ylabel("Empirical coverage")
    axes[0].set_title("Conformal interval coverage (test)")
    axes[0].legend()
    wd = [uc[t]["test_mean_width_km_s"] for t in tags]
    axes[1].bar(xs, wd, color="darkorange")
    axes[1].set_xticks(xs, tags, rotation=45, ha="right", fontsize=7)
    axes[1].set_ylabel("Mean interval width (km/s)")
    axes[1].set_title("90% interval width")
    axes[1].grid(alpha=0.3, axis="y")
    axes[0].grid(alpha=0.3, axis="y")
    save(fig, "fig07_uncertainty_conformal")


def fig_extreme():
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = [("quiet (<400)", -np.inf, 400), ("active (400-600)", 400, 600), ("storm (>600)", 600, np.inf)]
    x = np.arange(len(bins))
    w = 0.25
    for i, h in enumerate(H):
        pred = pd.read_parquet(paths()["predictions"] / f"random_forest_{h}h_test.parquet")
        maes = []
        for _, lo, hi in bins:
            m = (pred["y_true"] > lo) & (pred["y_true"] <= hi)
            maes.append(float(np.mean(np.abs(pred.loc[m, "y_true"] - pred.loc[m, "y_pred"]))) if m.any() else np.nan)
        ax.bar(x + (i - 1) * w, maes, w, label=f"{h} h")
    ax.set_xticks(x, [b[0] for b in bins])
    ax.set_ylabel("MAE (km/s)")
    ax.set_title("Dataset A — RF error by solar-wind activity level (test, by actual speed)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    save(fig, "fig08_extreme_events")


def fig_importance():
    imp = loadj("feature_importance.json")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, key, title in ((axes[0], "A_rf_1h", "Dataset A — RF 1h (OMNI)"),
                           (axes[1], "C_rf_1h", "Dataset C — RF 1h (OMNI+AIA)")):
        if key not in imp or "permutation" not in imp[key]:
            ax.set_visible(False)
            continue
        perm = imp[key]["permutation"]
        top = list(zip(perm["features"][:15], perm["importances_mean"][:15], strict=True))[::-1]
        ax.barh([t[0] for t in top], [t[1] for t in top], color="teal")
        ax.set_title(title + " — permutation importance (val)")
        ax.set_xlabel("MAE increase when feature shuffled")
    save(fig, "fig09_feature_importance")


def fig_residuals():
    pred = pd.read_parquet(paths()["predictions"] / "random_forest_1h_test.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].scatter(pred["y_true"], pred["y_pred"], s=4, alpha=0.4, color="steelblue")
    lims = [min(pred["y_true"].min(), pred["y_pred"].min()),
            max(pred["y_true"].max(), pred["y_pred"].max())]
    axes[0].plot(lims, lims, "r--", lw=1)
    axes[0].set_xlabel("Actual v_sw (km/s)")
    axes[0].set_ylabel("Predicted v_sw (km/s)")
    axes[0].set_title("Dataset A — RF 1h: actual vs predicted (test)")
    resid = pred["y_true"] - pred["y_pred"]
    axes[1].hist(resid, bins=60, color="steelblue", edgecolor="white")
    axes[1].axvline(0, color="r", lw=1)
    axes[1].set_xlabel("Residual (km/s)")
    axes[1].set_title(f"Residual distribution (bias={resid.mean():+.2f}, MAE={np.abs(resid).mean():.2f})")
    save(fig, "fig10_residual_diagnostics")


def fig_cme():
    pred = pd.read_parquet(paths()["predictions"] / "cme_random_forest_test.parquet")
    rec = loadj("cme_random_forest_metrics.json")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].scatter(pred["y_true"], pred["y_pred"], s=20, alpha=0.6, color="firebrick")
    lims = [min(pred["y_true"].min(), pred["y_pred"].min()),
            max(pred["y_true"].max(), pred["y_pred"].max())]
    axes[0].plot(lims, lims, "k--", lw=1)
    axes[0].set_xlabel("Actual transit time (h)")
    axes[0].set_ylabel("Predicted transit time (h)")
    med = rec["splits"]["test_median"]["MAE"]
    axes[0].set_title(f"CME arrival — RF test (MAE={rec['splits']['test']['MAE']:.1f} h; median baseline {med:.1f} h)")
    err = pred["y_true"] - pred["y_pred"]
    axes[1].hist(err, bins=40, color="firebrick", edgecolor="white")
    axes[1].axvline(0, color="k", lw=1)
    axes[1].set_xlabel("Transit-time error (h)")
    axes[1].set_title(f"Error distribution (bias={err.mean():+.1f} h)")
    save(fig, "fig11_cme_arrival")


def fig_deep_vs_trees():
    models = list(TREE) + ["gru", "tcn"]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(H))
    w = 0.13
    for i, m in enumerate(models):
        ys = []
        for h in H:
            try:
                rec = loadj(f"{m}_{h}h_metrics.json")
                ys.append((rec["splits"] if "splits" in rec else rec)["test"]["MAE"])
            except FileNotFoundError:
                ys.append(np.nan)
        ax.bar(x + (i - 2) * w, ys, w, label=LABELS[m])
    pers = [loadj(f"persistence_{h}h_metrics.json")["test"]["MAE"] for h in H]
    ax.plot(x, pers, "k--o", lw=2, label="Persistence")
    ax.set_xticks(x, [f"{h} h" for h in H])
    ax.set_ylabel("Test MAE (km/s)")
    ax.set_title("Deep models vs tree ensembles (retrained, per-horizon targets)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    save(fig, "fig12_deep_vs_trees")


def fig_data_coverage():
    P = paths()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    src = pd.read_parquet(P["omni_source_dir"] / "omni_2010_2026_clean.parquet")
    nn = src.isna().mean() * 100
    nn = nn[nn > 0].sort_values()
    axes[0].barh(nn.index, nn.values, color="slategray")
    axes[0].set_xlabel("Missing values (%)")
    axes[0].set_title(f"OMNIWeb 2010–2026 NaN rates ({len(src):,} rows)")
    aia = pd.read_parquet(P["processed"] / "aia_features_long.parquet")
    by_m = aia.groupby([aia["date"].str[:7], "channel"]).size().unstack(fill_value=0)
    axes[1].plot(range(len(by_m)), by_m.get(193, pd.Series(dtype=float)).values, label="193 Å", lw=0.8)
    axes[1].plot(range(len(by_m)), by_m.get(211, pd.Series(dtype=float)).values, label="211 Å", lw=0.8)
    axes[1].set_ylabel("Images per month")
    axes[1].set_title("SDO/AIA daily image coverage (00:00 UTC)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    # x ticks sparse
    step = max(len(by_m) // 8, 1)
    axes[1].set_xticks(range(0, len(by_m), step), by_m.index[::step], rotation=45, ha="right", fontsize=7)
    save(fig, "fig13_data_coverage")


def fig_workflow():
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off")
    boxes = [
        (0.02, 0.4, "OMNIWeb\nhourly 2010–2026\n24 params"),
        (0.22, 0.4, "Lag/rolling/time\nfeatures (55)\nchronological splits"),
        (0.44, 0.4, "Models A/B/C\nRF · XGB · LGBM\nGRU · TCN"),
        (0.66, 0.4, "Conformal UQ\n+ importance\n+ extremes"),
        (0.84, 0.4, "Verified\nmetrics +\nfigures"),
        (0.22, 0.05, "SDO/AIA 193+211\ndaily FITS 2010–2025\npropagation delay"),
        (0.44, 0.05, "CDAW CME catalog\nICME-matched events\ntransit-time model"),
    ]
    for x, y, t in boxes:
        ax.text(x + 0.07, y + 0.08, t, ha="center", va="center", fontsize=8,
                bbox={"boxstyle": "round,pad=0.4", "fc": "#eef4fb", "ec": "steelblue"})
    arrows = [((0.09, 0.48), (0.22, 0.48)), ((0.29, 0.48), (0.44, 0.48)),
              ((0.51, 0.48), (0.66, 0.48)), ((0.73, 0.48), (0.84, 0.48)),
              ((0.29, 0.13), (0.44, 0.13)), ((0.51, 0.13), (0.66, 0.30))]
    for (x1, y1), (x2, y2) in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops={"arrowstyle": "->", "color": "gray"})
    ax.set_title("Integrated framework — data flow")
    save(fig, "fig14_workflow")


def main():
    print("=" * 60, flush=True)
    print("STAGE 08 — figures", flush=True)
    print("=" * 60, flush=True)
    fig_mae_comparison()
    fig_r2_by_horizon()
    fig_skill()
    fig_ensemble()
    fig_abc()
    fig_delay_ablation()
    fig_conformal()
    fig_extreme()
    fig_importance()
    fig_residuals()
    fig_cme()
    fig_deep_vs_trees()
    fig_data_coverage()
    fig_workflow()
    n = len(list(paths()["figures"].glob("*.png")))
    print(f"[fig] total PNG figures: {n}")
    print("STAGE 08 OK")


if __name__ == "__main__":
    main()
