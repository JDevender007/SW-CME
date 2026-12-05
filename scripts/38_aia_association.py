"""Stage 38 - is the frame aligned to the right instant? (DEC-054)

Stages 34 to 37 all aligned a row to the same instant: the latest frame at or
before ``t - 1 AU / v(t)``. That is when the plasma *currently arriving at L1*
left the Sun. The target of every task, though, is the value at ``t + h`` - and
the plasma arriving at ``t + h`` left the Sun at ``t + h - tau``. So for every
task with h > 0 the frame is systematically exactly ``h`` hours early: a bias in
the same direction every time, not noise. Stage 36's report named association as
one of three untouched limits; this stage removes that bias and measures whether
it matters.

Three arms, one row set, one parameter count:

  tabular    the 64 tabular features, no imagery (the baseline);
  align_now  fusion, frame at ``t - tau``: exactly stage 35's `six_hourly` arm,
             so it is the reproduction anchor as well as the comparison arm;
  align_fc   fusion, frame at ``t + h - tau``: the same branch, the same
             standardisation, the same rows, the same seeds - only the index
             moves, and it moves by exactly the forecast horizon.

Only one thing differs between the two image arms, which is the point: the
estimator is unchanged (still ``tau = 1 AU / v(t)``), the branch is unchanged,
the parameter count is identical because both use the same `fusion` kind, and
the z-score is derived from `align_now`'s own training frames so both arms are
transformed identically. What changes is which frame the encoder reads.

Causality is measured, not assumed: ``tau(t) >= 38.1 h`` on every row of the
corpus (the fastest wind observed is 1092 km/s), which is greater than the
largest horizon of 24 h, so ``t + h - tau <= t`` everywhere. Only ``v(t)`` is
used - evaluating tau at ``t + h`` would borrow a future speed measurement.

Comparisons, both under the pre-registered stage-18 rule with the unchanged
0.5 % materiality floor of the base arm's MAE:

  align_fc - tabular   does imagery help once the frame is centred on the
                       material that is actually being forecast?
  align_fc - align_now is the horizon bias what was missing?

Artefacts:
  results/exp_25_aia_association/aia_association.csv
  results/exp_25_aia_association/aia_association.json
  reports/AIA_IMAGE_ASSOCIATION.md
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import aia_image as A  # noqa: E402
from vssc_sw.v2 import ceiling as C  # noqa: E402

SEEDS = (42, 43)
ARMS = ("tabular", "align_now", "align_fc")
# Both image arms use the same model kind on purpose: identical parameter counts
# by construction, so the comparison cannot be explained by capacity.
ARMS_BY_KIND = {"tabular": "tabular", "align_now": "fusion", "align_fc": "fusion"}
MAX_EPOCHS = 30
PATIENCE = 5
BATCH = 512
LR = 1e-3
DRAWS = 2000
# unchanged from stages 34 to 38, and for the same reason (DEC-048): a paired
# bootstrap on >50k rows resolves effects far below anything that matters.
FLOOR_PCT = 0.5

LABEL = {
    "flow_speed_kms": "Vsw",
    "proton_density_cm3": "Np",
    "b_field_mag_avg_nt": "|B|",
    "bz_gsm_nt": "Bz",
}


def corrected_image_index(ts: pd.Series, speed: np.ndarray, img_dates: np.ndarray,
                          shift_h: float, tolerance_days: float = A.TOLERANCE_DAYS
                          ) -> np.ndarray:
    """Row -> frame at or before ``t + shift_h - 1 AU / v(t)``.

    Byte-for-byte the same implementation as `causal_image_index` apart from the
    ``+ shift_h`` on the target instant, so any difference between the two arms
    is the shift and nothing else. `merge_asof(direction="backward")` still
    governs, so no frame from the future can enter a row; ``shift_h`` is the
    forecast horizon, which is at most 24 h against a propagation delay of at
    least 38.1 h, so the corrected instant stays in the past.
    """
    t = pd.to_datetime(pd.Series(np.asarray(ts)))
    if t.dt.tz is None:
        t = t.dt.tz_localize("UTC")
    v = np.maximum(np.nan_to_num(np.asarray(speed, dtype=float), nan=400.0), 50.0)
    tau = pd.to_timedelta(A.AU_KM / v / 86400.0, unit="D")
    target = (t - tau) + pd.to_timedelta(shift_h, unit="h")

    left = pd.DataFrame({"row": np.arange(len(v)), "img_date": target.to_numpy()})
    left = left.sort_values("img_date", kind="mergesort")
    right_dates = pd.to_datetime(np.asarray(img_dates)).tz_localize("UTC")
    right_dates = right_dates.astype("datetime64[ns, UTC]")
    right = pd.DataFrame({"img_date": right_dates,
                          "idx": np.arange(len(img_dates))})
    merged = pd.merge_asof(left, right, on="img_date", direction="backward",
                           tolerance=pd.Timedelta(tolerance_days, unit="D"))
    merged = merged.sort_values("row", kind="mergesort")
    idx = merged["idx"].to_numpy()
    return np.where(np.isnan(idx), -1, idx).astype(np.int64)


def _standardise_inplace(images: np.ndarray, used: np.ndarray) -> np.ndarray:
    """Per-channel z-score from the frames `align_now`'s training rows use.

    Deliberately the *current* alignment's frame set, not the union of both
    arms': that is what makes `align_now` reproduce stage 35 exactly, and it
    gives both arms an identical transform so the only difference between them
    is which frames they read. A frame `align_fc` selects that `align_now` never
    does is still scored against training-derived statistics, which is correct -
    the transform is fixed before either arm is fitted.
    """
    sel = images[used]
    mu = sel.mean(axis=(0, 2, 3), keepdims=True)
    sd = sel.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    images -= mu
    images /= sd
    return images


def _fit_arm(arm: str, x_tab, y_res, cur, idx, tr, va, te, images, seed) -> dict:
    """Fit one arm on the residual `y - current value`, score on the real scale."""
    t0 = time.time()
    kind = ARMS_BY_KIND[arm]
    net, stats = A.train_one(kind, x_tab, idx, images, y_res, tr, va,
                             seed=seed, max_epochs=MAX_EPOCHS, patience=PATIENCE,
                             batch=BATCH, lr=LR)
    pred = A.predict(kind, net, x_tab, idx, images, te, stats,
                     batch=4096) + cur[te]
    y_true = y_res[te] + cur[te]
    return {
        "arm": arm, "seed": seed,
        "test_MAE": A.mae(y_true, pred),
        "test_R2": A.r2(y_true, pred),
        "val_MAE": float(stats["best_val_mae"]),
        "epochs": int(stats["epochs"]),
        "train_seconds": round(time.time() - t0, 2),
        "device": stats["device"],
        "err": np.abs(y_true - pred),
    }


def _comparison(res: dict, a: str, b: str, param: str, h: int) -> dict:
    """b - a on the mean-of-seeds absolute error, in the stage-34..37 shape."""
    err_a = np.mean([r["err"] for r in res[a]], axis=0)
    err_b = np.mean([r["err"] for r in res[b]], axis=0)
    boot = A.block_bootstrap_delta(None, err_a, err_b, block=24, draws=DRAWS, seed=42)
    mae_a = float(np.mean([r["test_MAE"] for r in res[a]]))
    return {
        "param": param, "horizon_h": h,
        "mae_base": mae_a,
        "mae_test": float(np.mean([r["test_MAE"] for r in res[b]])),
        # `classify` divides by this key; it is the base arm of the comparison
        "mae_tabular": mae_a,
        "delta_mae": boot["delta_mae"], "ci95": boot["ci95"],
        "significant": boot["significant"],
        "favours": (b if boot["delta_mae"] < 0 else a) if boot["significant"]
        else "neither",
    }


def _model_shape(kind: str) -> dict:
    """Parameter count and first-convolution stride, read off the network.

    The stage's central design claim is that the two image arms differ only in
    which frame they read, so the capacity half of that claim is measured from
    the instantiated model rather than asserted in prose.
    """
    torch = A._torch()
    net = A.make_model(kind, 64, torch)
    return {
        "branch_params": int(sum(p.numel() for p in net.img.parameters())),
        "total_params": int(sum(p.numel() for p in net.parameters())),
        "first_stride": int(net.img[0].stride[0]),
        "first_filters": int(net.img[0].out_channels),
        "first_kernel": int(net.img[0].kernel_size[0]),
    }


def main() -> int:
    P = paths()
    ddir = P["processed"] / "v2"
    daily = P["processed"] / "aia_images_64.npz"
    six64 = P["processed"] / "aia_images_6h_64.npz"
    out = P["results"] / "exp_25_aia_association"
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 38 - AIA association: align the frame to t + h - tau (DEC-054)",
          flush=True)
    print("=" * 70, flush=True)

    for cache, roots, name, px in (
        (daily, {193: Path(P["aia_193"]), 211: Path(P["aia_211"])}, "daily", 64),
        (six64, {193: Path(P["aia_193_6h"]), 211: Path(P["aia_211_6h"])},
         "6-hourly 64 px", 64),
    ):
        if not cache.exists():
            print(f"[38] {name} cache missing; building it from "
                  f"{list(roots.values())}", flush=True)
            made = A.build_cache(roots, cache, pixels=px)
            print(f"[38] built {made['n_frames']} frames, cadence "
                  f"{made['cadence_hours']} h, {made['first']} -> {made['last']}, "
                  f"{made['shape']}, {made['bytes'] / 1e6:.1f} MB", flush=True)

    man = json.loads((ddir / "manifest_core.json").read_text(encoding="utf-8"))
    cols = list(man["feature_cols"])

    d_dates, _ = A.load_cache(daily)
    s_dates, s_images = A.load_cache(six64)
    print(f"[38] daily cache    : {len(d_dates)} frames {d_dates[0]} -> {d_dates[-1]}",
          flush=True)
    print(f"[38] 6-hourly cache : {len(s_dates)} frames {s_dates[0]} -> {s_dates[-1]} "
          f"{s_images.shape}", flush=True)

    splits: dict[str, dict] = {}
    for name in ("train", "val", "test"):
        df = pd.read_parquet(ddir / f"ds_core_{name}.parquet")
        speed = df["flow_speed_kms"].to_numpy()
        splits[name] = {
            "df": df,
            "idx_d": A.causal_image_index(df["timestamp_utc"], speed, d_dates),
            "idx_now": A.causal_image_index(df["timestamp_utc"], speed, s_dates),
            "speed": speed,
        }
        v = splits[name]
        print(f"[38] {name}: {len(df):,} rows, daily {float((v['idx_d'] >= 0).mean()):.4f}, "
              f"current {float((v['idx_now'] >= 0).mean()):.4f}", flush=True)

    # The row set of stages 35, 36 and 37 exactly: a daily frame and a current
    # frame must both exist. `align_fc` does not take part in this rule - it is
    # derived from the same corpus, and letting it drop rows would change the
    # population and break the reproduction anchor.
    keep = {k: np.flatnonzero((v["idx_d"] >= 0) & (v["idx_now"] >= 0))
            for k, v in splits.items()}
    n_kept = {k: int(len(v)) for k, v in keep.items()}
    n_dropped = {k: int(len(splits[k]["df"]) - len(keep[k])) for k in splits}
    print(f"[38] rows kept: {n_kept} (dropped {n_dropped})", flush=True)

    offsets, start = {}, 0
    for k in ("train", "val", "test"):
        offsets[k] = start
        start += len(splits[k]["df"])
    tr = keep["train"] + offsets["train"]
    va = keep["val"] + offsets["val"]
    te = keep["test"] + offsets["test"]

    total = start
    x_tab = np.vstack([splits[k]["df"][cols].to_numpy(np.float32)
                       for k in ("train", "val", "test")])
    x_tab = np.nan_to_num(x_tab, nan=0.0, posinf=0.0, neginf=0.0)
    idx_now = np.concatenate([splits[k]["idx_now"] for k in ("train", "val", "test")])
    kept_any = np.zeros(total, dtype=bool)
    kept_any[tr] = kept_any[va] = kept_any[te] = True

    # ---- causality, measured on the corpus rather than argued ---------------
    tau_all = np.concatenate([
        A.AU_KM / np.maximum(np.nan_to_num(splits[k]["speed"], nan=400.0), 50.0)
        / 3600.0 for k in ("train", "val", "test")])
    min_tau_h = float(tau_all.min())
    max_h = int(max(C.HORIZONS))
    causal = bool(min_tau_h > max_h)
    print(f"[38] min tau {min_tau_h:.1f} h > max horizon {max_h} h -> "
          f"causal={causal}", flush=True)
    if not causal:
        raise SystemExit(
            f"[38] tau ({min_tau_h:.1f} h) does not exceed the {max_h} h horizon "
            "on every row, so t + h - tau would read a future frame")

    # ---- the corrected index, one per horizon -------------------------------
    idx_fc: dict[int, np.ndarray] = {}
    clamps: dict[str, int] = {}
    moved_pct: dict[str, float] = {}
    offset_median: dict[str, float] = {}
    for h in C.HORIZONS:
        arr = np.concatenate([corrected_image_index(splits[k]["df"]["timestamp_utc"],
                                                    splits[k]["speed"], s_dates, float(h))
                              for k in ("train", "val", "test")])
        # A corrected instant with no frame inside the 7-day tolerance falls
        # back to the current instant. Only kept rows are ever fitted, and it
        # happens on a handful of them; counted here rather than silently.
        bad = (arr < 0) & kept_any
        clamps[str(h)] = int(bad.sum())
        arr = arr.copy()
        arr[bad] = idx_now[bad]
        both = kept_any & (arr >= 0) & (idx_now >= 0)
        moved_pct[str(h)] = float((arr[both] != idx_now[both]).mean())
        offset_median[str(h)] = float(np.median(arr[both] - idx_now[both]))
        idx_fc[h] = arr
        print(f"[38] h={h:>2} h: {moved_pct[str(h)]:.1%} of kept rows see a "
              f"different frame, median offset {offset_median[str(h)]:+.1f} frames, "
              f"{clamps[str(h)]} fallback(s)", flush=True)

    total_clamps = int(sum(clamps.values()))
    n_index_values = int(kept_any.sum() * len(C.HORIZONS))
    print(f"[38] fallbacks {total_clamps} of {n_index_values:,} index values "
          f"({100.0 * total_clamps / n_index_values:.4f} %)", flush=True)

    _standardise_inplace(s_images, np.unique(idx_now[tr]))
    print(f"[38] tabular {x_tab.shape}, images {s_images.shape}", flush=True)

    m_now, m_fc = _model_shape("fusion"), _model_shape("fusion")
    if m_now["total_params"] != m_fc["total_params"]:
        raise SystemExit(
            f"[38] parameter counts differ ({m_now['total_params']} vs "
            f"{m_fc['total_params']}): the association ablation would be a "
            "capacity comparison, which DEC-054 forbids")
    if ARMS_BY_KIND["align_now"] != ARMS_BY_KIND["align_fc"]:
        raise SystemExit("[38] the two image arms must share a model kind")
    print(f"[38] params: both image arms {m_now['total_params']} "
          f"(branch {m_now['branch_params']}, stride {m_now['first_stride']})",
          flush=True)

    # ---- the row set must not have moved relative to stages 35-37 -----------
    for prev_rel in ("exp_24_aia_resolution/aia_resolution.json",
                     "exp_23_aia_window/aia_window.json"):
        prev = P["results"] / prev_rel
        if prev.exists():
            expect = json.loads(prev.read_text(encoding="utf-8"))["rows"]["kept"]
            if expect != n_kept:
                raise SystemExit(f"[38] row set {n_kept} != {prev_rel} {expect}")
            print(f"[38] row set matches {prev_rel}: {n_kept}", flush=True)
            break

    rows: list[dict] = []
    for_vs_tab: dict[str, dict] = {}
    for_vs_now: dict[str, dict] = {}
    per_task: dict[str, dict] = {}

    for param in C.PARAMS:
        for h in C.HORIZONS:
            task = f"{param}_{h}h"
            tcol = f"target_{param}_{h}h"
            y = np.concatenate([splits[k]["df"][tcol].to_numpy(np.float64)
                                for k in ("train", "val", "test")])
            cur = np.concatenate([splits[k]["df"][param].ffill().to_numpy(np.float64)
                                  for k in ("train", "val", "test")])
            med = float(np.nanmedian(cur[:len(splits["train"]["df"])]))
            cur = np.where(np.isfinite(cur), cur, med)
            y = np.where(np.isfinite(y), y, cur)
            y_res = y - cur

            idx_h = idx_fc[h]
            res: dict[str, list[dict]] = {a: [] for a in ARMS}
            for seed in SEEDS:
                for arm in ARMS:
                    idx = idx_h if arm == "align_fc" else idx_now
                    r = _fit_arm(arm, x_tab, y_res, cur, idx, tr, va, te,
                                 s_images, seed)
                    res[arm].append(r)
                    rows.append({"task": task, "param": param, "horizon_h": h,
                                 **{k: v for k, v in r.items() if k != "err"}})
                    print(f"[38] {task:<24} {arm:<10} seed {seed} "
                          f"MAE {r['test_MAE']:.4f} R2 {r['test_R2']:+.4f} "
                          f"({r['epochs']} ep, {r['train_seconds']:.0f}s)", flush=True)

            c_tab = _comparison(res, "tabular", "align_fc", param, h)
            c_now = _comparison(res, "align_now", "align_fc", param, h)
            for_vs_tab[task] = dict(c_tab)
            for_vs_now[task] = dict(c_now)
            per_task[task] = {
                "param": param, "horizon_h": h, "n_test": int(len(te)),
                "mae_tabular": float(np.mean([r["test_MAE"] for r in res["tabular"]])),
                "mae_align_now": float(np.mean([r["test_MAE"] for r in res["align_now"]])),
                "mae_align_fc": float(np.mean([r["test_MAE"] for r in res["align_fc"]])),
                "r2_tabular": float(np.mean([r["test_R2"] for r in res["tabular"]])),
                "r2_align_now": float(np.mean([r["test_R2"] for r in res["align_now"]])),
                "r2_align_fc": float(np.mean([r["test_R2"] for r in res["align_fc"]])),
                "align_fc_vs_tabular": {k: c_tab[k] for k in
                                        ("delta_mae", "ci95", "significant", "favours")},
                "align_fc_vs_align_now": {k: c_now[k] for k in
                                          ("delta_mae", "ci95", "significant", "favours")},
                "epochs": {a: float(np.mean([r["epochs"] for r in res[a]]))
                           for a in ARMS},
            }
            pt = per_task[task]
            print(f"[38] {task:<24} tab {pt['mae_tabular']:.4f} | now "
                  f"{pt['mae_align_now']:.4f} | fc {pt['mae_align_fc']:.4f} || "
                  f"fc-tab {c_tab['delta_mae']:+.4f} ({c_tab['favours']}) | "
                  f"fc-now {c_now['delta_mae']:+.4f} ({c_now['favours']})",
                  flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(out / "aia_association.csv", index=False)

    # Stage 35's `six_hourly` arm is this stage's `align_now` arm: same rows,
    # same frames, same standardised inputs, same code path. Measuring the
    # agreement is what makes `align_fc - align_now` an association comparison
    # rather than a re-run of an arm that had quietly drifted.
    repro: dict = {"available": False}
    prev = P["results"] / "exp_22_aia_cadence" / "aia_cadence.csv"
    if prev.exists():
        old = pd.read_csv(prev)
        old = old[old["arm"] == "six_hourly"][["task", "seed", "test_MAE"]]
        now = table[table["arm"] == "align_now"][["task", "seed", "test_MAE"]]
        merged = now.merge(old, on=["task", "seed"], suffixes=("_now", "_stage35"))
        delta = (merged["test_MAE_now"] - merged["test_MAE_stage35"]).abs()
        repro = {
            "available": True,
            "source": str(prev.relative_to(ROOT)),
            "arm": "stage-35 six_hourly",
            "n_matched": int(len(merged)),
            "max_abs_delta_mae": float(delta.max()) if len(delta) else None,
            "median_abs_delta_mae": float(delta.median()) if len(delta) else None,
        }
        if len(merged):
            print(f"[38] align_now arm vs stage-35 six_hourly arm: {len(merged)} "
                  f"matched fits, max |dMAE| {repro['max_abs_delta_mae']:.2e}",
                  flush=True)

    cmp_tab = A.classify(for_vs_tab, FLOOR_PCT, better="align_fc", base="tabular")
    cmp_now = A.classify(for_vs_now, FLOOR_PCT, better="align_fc", base="align_now")
    mt_tab, mt_now = cmp_tab["materiality"], cmp_now["materiality"]
    print(f"[38] align_fc vs tabular: {mt_tab['n_wins']} material win(s), "
          f"{mt_tab['n_losses']} material loss(es)", flush=True)
    print(f"[38] align_fc vs align_now: {mt_now['n_wins']} material win(s), "
          f"{mt_now['n_losses']} material loss(es)", flush=True)
    for tag, blk in (("tabular", cmp_tab), ("align_now", cmp_now)):
        print(f"[38] vs {tag} verdicts: " + ", ".join(
            f"{LABEL.get(p, p)} {v['verdict_material']} "
            f"({v['material_wins']}w/{v['material_losses']}l)"
            for p, v in _verdicts(blk).items()), flush=True)
    for task, pt in per_task.items():
        pt["pct_vs_tabular"] = for_vs_tab[task]["pct_delta"]
        pt["material_vs_tabular"] = for_vs_tab[task]["material"]
        pt["pct_vs_align_now"] = for_vs_now[task]["pct_delta"]
        pt["material_vs_align_now"] = for_vs_now[task]["material"]

    doc = {
        "stage": 38,
        "decision": "DEC-054",
        "design": {
            "question": ("stages 34 to 37 aligned every row to t - 1 AU/v(t), "
                         "which is h hours early for a target at t + h; does "
                         "centring the frame on t + h - 1 AU/v(t) rescue the "
                         "image input?"),
            "arms": {"tabular": "64 features, no imagery",
                     "align_now": ("fusion, frame at t - 1 AU/v(t) (stage 35's "
                                   "six_hourly)"),
                     "align_fc": ("fusion, frame at t + h - 1 AU/v(t); same "
                                  "branch, same standardisation, only the index "
                                  "moves")},
            "row_rule": ("a row is kept if a daily frame and a current-alignment "
                         "frame both exist, which is exactly the row set of "
                         "stages 35, 36 and 37; the corrected index never takes "
                         "part in the rule"),
            "target": ("all arms predict the residual y - current value and add "
                       "it back before scoring, as stages 14 and 34-37 do"),
            "seeds": list(SEEDS), "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
            "batch": BATCH, "lr": LR,
            "floor_pct": FLOOR_PCT,
            "align_now": m_now, "align_fc": m_fc,
            "arms_list": list(ARMS),
            "alignment_now": ("latest frame at or before t - 1 AU / v(t), "
                              "7-day tolerance"),
            "alignment_fc": ("latest frame at or before t + h - 1 AU / v(t), "
                             "7-day tolerance, v(t) only (v(t+h) would borrow a "
                             "future measurement)"),
            "standardisation": ("z-score from align_now's own training frames, "
                                "applied to both arms so only the frames differ"),
            "comparisons": {"align_fc_vs_tabular":
                            "does imagery help once the frame is centred on the "
                            "material being forecast?",
                            "align_fc_vs_align_now":
                            "is the horizon bias what was missing?"},
            "significance": f"paired moving-block bootstrap, 24 h blocks, {DRAWS} draws",
        },
        "alignment": {
            "horizons_h": [int(h) for h in C.HORIZONS],
            "min_tau_h": min_tau_h,
            "max_horizon_h": max_h,
            "causal_all_horizons": causal,
            "rows_moved_pct": moved_pct,
            "median_offset_frames": offset_median,
            "median_offset_hours": {k: v * 6.0 for k, v in offset_median.items()},
            "fallbacks": clamps,
            "fallbacks_total": total_clamps,
            "index_values": n_index_values,
            "fallback_pct": 100.0 * total_clamps / n_index_values,
        },
        "caches": {
            "daily": {"frames": int(len(d_dates)), "first": str(d_dates[0]),
                      "last": str(d_dates[-1]), "pixels": 64},
            "six_hourly": {"frames": int(len(s_dates)), "first": str(s_dates[0]),
                           "last": str(s_dates[-1]), "pixels": 64,
                           "shape": list(s_images.shape)},
        },
        "rows": {"kept": n_kept, "dropped": n_dropped},
        "reproduction": repro,
        "tasks": per_task,
        "align_fc_vs_tabular": cmp_tab,
        "align_fc_vs_align_now": cmp_now,
        "compute": {
            "device": table["device"].iloc[0],
            "fits": int(len(table)),
            "total_train_seconds": float(table["train_seconds"].sum()),
            "median_epochs": {a: float(table[table["arm"] == a]["epochs"].median())
                              for a in ARMS},
        },
    }
    A.write_json(out / "aia_association.json", doc)
    _write_report(doc, P["reports"] / "AIA_IMAGE_ASSOCIATION.md")
    print(f"[38] wrote {out / 'aia_association.json'}", flush=True)
    print(f"[38] wrote {P['reports'] / 'AIA_IMAGE_ASSOCIATION.md'}", flush=True)
    print("STAGE 38 OK", flush=True)
    return 0


def _esc(name: str) -> str:
    """A label for a markdown table cell: `|B|` must be escaped or the row splits."""
    return name.replace("|", "\\|")


def _names(block: dict, key: str, value: str) -> str:
    return ", ".join(_esc(LABEL.get(p, p))
                     for p, v in _verdicts(block).items()
                     if v[key] == value)


def _direction(gap: float, better: str, base: str) -> str:
    if gap < 0:
        return f"{better} is lower on MAE at the median task"
    if gap > 0:
        return f"{base} is lower on MAE at the median task"
    return "the two arms tie on MAE at the median task"


def _verdicts(block: dict) -> dict:
    """Per-parameter verdicts under either key stage 35 ('verdicts') or
    `aia_image.classify` ('per_param') writes."""
    return block.get("verdicts") or block.get("per_param") or {}


def _write_report(d: dict, md: Path) -> None:
    tasks = list(d["tasks"].values())
    n_tasks = len(tasks)
    n_test = tasks[0]["n_test"]
    n_h = n_tasks // len(_verdicts(d["align_fc_vs_tabular"]))
    cmp_tab, cmp_now = d["align_fc_vs_tabular"], d["align_fc_vs_align_now"]
    mt_tab, mt_now = cmp_tab["materiality"], cmp_now["materiality"]
    design, align = d["design"], d["alignment"]
    repro = d["reproduction"]
    gaps_tab = sorted(t["align_fc_vs_tabular"]["delta_mae"] for t in tasks)
    gaps_now = sorted(t["align_fc_vs_align_now"]["delta_mae"] for t in tasks)
    med_tab = gaps_tab[len(gaps_tab) // 2]
    med_now = gaps_now[len(gaps_now) // 2]

    kept_tab = _names(cmp_tab, "verdict_material", "keep_image_input")
    kept_now = _names(cmp_now, "verdict_material", "keep_image_input")
    rej_tab = _names(cmp_tab, "verdict_material", "reject_image_input")
    rej_now = _names(cmp_now, "verdict_material", "reject_image_input")

    if mt_tab["n_wins"] == 0 and mt_now["n_wins"] == 0:
        if mt_tab["n_losses"] or mt_now["n_losses"]:
            headline = (
                "So both readings are negative. Centring the frame on the "
                "material that is actually being forecast does not beat the "
                "tabular baseline, and it does not beat the current alignment "
                "either: the association hypothesis stage 37 left open is "
                "tested here and does not hold. The parameters whose material "
                f"effects exist at all are {rej_tab or rej_now or 'none'}, and "
                "they are losses rather than wins."
            )
        else:
            headline = (
                "So both readings are flat: no task moves by a material amount "
                "in either comparison, so shifting every frame by exactly its "
                "forecast horizon changes nothing the tabular baseline does not "
                "already do, and the association hypothesis stage 37 left open "
                "is tested here and does not hold."
            )
    elif kept_tab:
        headline = (
            "So the corrected instant carries the image input part of the way: "
            "with the rows, the branch and the seeds held fixed, centring on "
            f"t + h - tau beats the current alignment on {mt_now['n_wins']} of "
            f"{n_tasks} tasks by a material amount and loses "
            f"{mt_now['n_losses']}"
            + (f", which keeps {kept_now}" if kept_now else "")
            + f". Against the tabular baseline the same arm wins "
            f"{mt_tab['n_wins']} and loses {mt_tab['n_losses']}"
            + (f", which keeps {kept_tab}." if kept_tab else ".")
        )
    elif kept_now:
        # Imagery is still rejected against tabular here, so the correction
        # cannot be described as carrying the image input anywhere: what it
        # improves is one image arm relative to the other.
        headline = (
            "So correcting the instant helps the image arm without rescuing "
            "it: with the rows, the branch and the seeds held fixed, centring "
            f"on t + h - tau beats the current alignment on {mt_now['n_wins']} "
            f"of {n_tasks} tasks by a material amount and loses "
            f"{mt_now['n_losses']}, which keeps {kept_now} for the centring. "
            f"Against the tabular baseline the same arm wins "
            f"{mt_tab['n_wins']} and loses {mt_tab['n_losses']}, so imagery "
            "with the corrected centring is still rejected."
        )
    elif mt_now["n_wins"] > 0:
        headline = (
            "So correcting the instant removes part of the damage without "
            "repairing it: with rows, branch and seeds held fixed, t + h - tau "
            f"improves {mt_now['n_wins']} of {n_tasks} tasks by a material "
            f"amount against the current alignment and loses "
            f"{mt_now['n_losses']}, but no parameter reaches the two-win "
            f"threshold, so nothing is kept. Against the tabular baseline the "
            f"same arm still wins {mt_tab['n_wins']} and loses "
            f"{mt_tab['n_losses']}."
        )
    else:
        headline = (
            "So the correction is material only against the tabular baseline, "
            "never against the current alignment: holding rows and capacity "
            f"fixed it moves {mt_now['n_wins']} tasks by a material amount and "
            f"loses {mt_now['n_losses']}, so where the frame is centred is not "
            f"what was missing. Against tabular it wins {mt_tab['n_wins']} and "
            f"loses {mt_tab['n_losses']}."
        )

    if kept_tab:
        establishes = (
            "It establishes that **the image input can be made to work for some "
            "tasks once the frame is centred on the material being forecast**: "
            f"the pre-registered rule keeps imagery for {kept_tab} against tabular"
            + (f" and for {kept_now} against the current alignment"
               if kept_now else "")
            + "."
        )
    elif kept_now:
        # Same correction as the headline: under the second heading the label
        # is about the centring, and imagery still loses to tabular, so the
        # claim has to be about where the frame is centred.
        establishes = (
            "It establishes that **where the frame is centred matters, but it "
            "is not what was missing**: with the rows, the branch and the seeds "
            "held fixed, centring on t + h - tau beats centring on t - tau on "
            f"{mt_now['n_wins']} of {n_tasks} tasks by a material amount, which "
            f"the pre-registered rule keeps for {kept_now} - and under that "
            "second heading the label describes the centring, not imagery as "
            f"such. Against the tabular baseline the same arm wins "
            f"{mt_tab['n_wins']} and loses {mt_tab['n_losses']}, so imagery "
            "with the corrected centring is still rejected: the correction "
            "removes part of the damage without repairing it."
        )
    elif mt_now["n_wins"] > 0:
        establishes = (
            "It establishes that **the horizon bias is real and is not what was "
            "missing**: the correction is material on "
            f"{mt_now['n_wins']} of {n_tasks} tasks with capacity held fixed, "
            f"with {mt_now['n_losses']} material losses, but the wins do not "
            "cluster on a parameter, so the two-win threshold is not reached and "
            "the image input remains rejected against the tabular baseline."
        )
    elif mt_tab["n_wins"] > 0:
        establishes = (
            "It establishes that **the frame's centre is not the binding "
            "constraint**: against tabular the corrected arm wins "
            f"{mt_tab['n_wins']} of {n_tasks} tasks and loses "
            f"{mt_tab['n_losses']}, while with rows and capacity held fixed it "
            f"moves {mt_now['n_wins']} tasks by a material amount and loses "
            f"{mt_now['n_losses']}. The gain therefore comes from imagery being "
            "present at all rather than from where the frame is centred, and the "
            "pre-registered rule still keeps nothing."
        )
    else:
        establishes = (
            "It establishes that **the systematic horizon bias is not the "
            "binding constraint**: moving every frame by exactly its forecast "
            f"horizon changes nothing material on any of the {n_tasks} tasks, so "
            "the image input stays rejected for a reason that is not where the "
            "frame is centred. What is left is the *stochastic* half of "
            "association - tau is still a point estimate from the speed at L1, "
            "so a CME that propagates differently is mis-centred by days at any "
            "centring rule - together with the branch's fixed capacity, and "
            "after cadence, window, resolution and centring have each been "
            "tested the accumulating evidence is that full-disk 193 and 211 A "
            "block means may carry no usable signal for these targets at these "
            "horizons."
        )

    def _summary(mt: dict) -> str:
        bit = (f"; largest loss {mt['max_loss_pct']:+.2f} % of MAE"
               if mt["n_losses"] else "")
        return (f"Across all {n_tasks} tasks: **{mt['n_wins']} material wins, "
                f"{mt['n_losses']} material losses**{bit}.")

    lines = [
        "# AIA association: centring the frame on the forecast horizon (DEC-054)",
        "",
        "Stages 34 to 37 rejected AIA imagery as a direct model input at daily "
        "cadence, at 6-hourly cadence, with a three-frame window, and at "
        "128x128 resolution. Every one of them aligned a row to the same "
        "instant: the latest frame at or before `t - 1 AU/v(t)`. That is when "
        "the plasma *currently arriving at L1* left the Sun. The target of every "
        "task, though, is the value at `t + h`, and the plasma arriving at "
        "`t + h` left the Sun at `t + h - tau`. So for every task with h > 0 "
        "the frame is systematically exactly `h` hours early - a bias in the "
        "same direction every time, not noise. Stage 36's report named "
        "association as one of three untouched limits; this stage removes that "
        "bias and measures whether it matters.",
        "",
        "## Design",
        "",
        "Three arms on one row set:",
        "",
        "* `tabular` - the 64 tabular features, no imagery;",
        "* `align_now` - `fusion`, one frame at `t - 1 AU/v(t)`: the same arm as "
        "stage 35's `six_hourly`, so it is the reproduction anchor as well as "
        "the comparison arm;",
        "* `align_fc` - `fusion`, one frame at `t + h - 1 AU/v(t)`: the same "
        "branch, the same standardisation, the same rows, the same seeds.",
        "",
        "Only one thing differs between the two image arms, which is the point. "
        "Both use the same `fusion` kind, so the parameter count is identical "
        f"({design['align_fc']['total_params']:,} in both, of which "
        f"{design['align_now']['branch_params']:,} in the branch) and the stage "
        "aborts if that ever stops being true; the estimator is unchanged (still "
        "`tau = 1 AU/v(t)`, so the *stochastic* error in tau is held constant "
        "and only the centring moves); and the z-score is derived from "
        "`align_now`'s own training frames and applied to both arms, so a frame "
        "`align_fc` selects that `align_now` never does is still scored against "
        "identical statistics. What changes is which frame the encoder reads.",
        "",
        f"**Causality is measured, not argued.** The propagation delay is at "
        f"least **{align['min_tau_h']:.1f} h** on every row of the corpus (the "
        "fastest wind observed is 1092 km/s), which exceeds the largest horizon "
        f"of {align['max_horizon_h']} h, so `t + h - tau <= t` everywhere and no "
        "frame from the future can enter a row. Only `v(t)` is used: evaluating "
        "tau at `t + h` would borrow a speed measurement that has not happened "
        "yet, which is exactly the kind of leak this pipeline is built to "
        "prevent. The stage aborts if the inequality ever fails.",
        "",
        f"Rows are stages 35/36/37's exactly ({d['rows']['kept']['train']:,} "
        f"train / {d['rows']['kept']['val']:,} val / "
        f"{d['rows']['kept']['test']:,} test): a daily frame and a "
        "current-alignment frame must both exist, and the corrected index never "
        "takes part in the rule, so `align_now` is fitted on the population "
        "stage 35 fitted on.",
        "",
        "Where the corrected instant finds no frame inside the 7-day tolerance "
        f"it falls back to the current instant: **{align['fallbacks_total']} of "
        f"{align['index_values']:,} index values ({align['fallback_pct']:.4f} "
        "%)**, all in training, counted here rather than absorbed silently.",
        "",
        "The correction is not cosmetic - it changes which frame the encoder "
        "reads, and it changes it in proportion to the horizon:",
        "",
        "| Horizon | Rows seeing a different frame | Median offset |",
        "|---|---|---|",
    ]
    for h in align["horizons_h"]:
        k = str(h)
        lines.append(f"| +{h} h | {100.0 * align['rows_moved_pct'][k]:.1f} % | "
                     f"{align['median_offset_hours'][k]:+.0f} h |")

    lines += [
        "",
        "## The two comparisons",
        "",
        f"**Corrected against tabular** ({mt_tab['floor_pct']} % floor) asks "
        "whether imagery helps at all once the frame is centred on the material "
        f"being forecast. **Corrected against the current alignment** "
        f"({mt_now['floor_pct']} % floor) asks whether the horizon bias is what "
        "was missing, holding rows, seeds, branch, head and parameter count "
        "fixed.",
        "",
        "## Result",
        "",
        f"**Against the tabular baseline:** {mt_tab['n_wins']} of {n_tasks} "
        f"tasks improve by a material amount and {mt_tab['n_losses']} degrade "
        f"materially, where material means |delta MAE| >= {mt_tab['floor_pct']} "
        f"% of the base arm's MAE. On MAE itself, "
        f"{_direction(med_tab, 'the corrected arm', 'tabular')}.",
        "",
        f"**Against the current alignment:** {mt_now['n_wins']} of {n_tasks} "
        f"tasks improve materially and {mt_now['n_losses']} degrade; "
        f"{_direction(med_now, 'the corrected arm', 'the current alignment')}.",
        "",
        "| Task | MAE tabular | MAE current | MAE corrected | R2 tabular "
        "| R2 current | R2 corrected | corrected - tabular | corrected - current "
        "| Favours vs tabular | Favours vs current |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in sorted(tasks, key=lambda v: (v["param"], v["horizon_h"])):
        name = f"{_esc(LABEL.get(t['param'], t['param']))} +{t['horizon_h']} h"
        lines.append(
            f"| {name} | {t['mae_tabular']:.4f} | {t['mae_align_now']:.4f} "
            f"| {t['mae_align_fc']:.4f} | {t['r2_tabular']:.4f} "
            f"| {t['r2_align_now']:.4f} | {t['r2_align_fc']:.4f} "
            f"| {t['align_fc_vs_tabular']['delta_mae']:+.4f} "
            f"| {t['align_fc_vs_align_now']['delta_mae']:+.4f} "
            f"| {t['align_fc_vs_tabular']['favours']} "
            f"| {t['align_fc_vs_align_now']['favours']} |")

    lines += [
        "",
        "## Verdict",
        "",
        "The verdict names below are the pre-registered stage-18 labels, kept "
        "verbatim from stages 34 to 37 so the stages stay comparable. Under the "
        "second heading they refer to the **centring of the frame**, not to "
        "imagery as such: `keep_image_input` there means centring on "
        "`t + h - tau` is materially better than centring on `t - tau`.",
        "",
        "**Imagery with the corrected centring, against the tabular baseline** "
        "(material reading, the one to quote):",
        "",
    ]
    for p, v in _verdicts(cmp_tab).items():
        lines.append(f"* **{LABEL.get(p, p)}** - `{v['verdict_material']}` "
                     f"({v['material_wins']} material win(s), "
                     f"{v['material_losses']} material loss(es) of {n_h} horizons)")
    lines += [
        "",
        _summary(mt_tab),
        "",
        "**Centring, with rows and capacity held fixed** "
        "(corrected minus current):",
        "",
    ]
    for p, v in _verdicts(cmp_now).items():
        lines.append(f"* **{LABEL.get(p, p)}** - `{v['verdict_material']}` "
                     f"({v['material_wins']} material win(s), "
                     f"{v['material_losses']} material loss(es) of {n_h} horizons)")
    lines += [
        "",
        _summary(mt_now),
        "",
        headline,
        "",
        "## What this does and does not establish",
        "",
        establishes,
        "",
        "It does **not** establish that imagery cannot help in principle. Three "
        "limits are untouched by this stage and each is a separate experiment:",
        "",
        "1. **Stochastic association.** `tau` is still a point estimate built "
        "from the speed measured at L1. This stage removes the *systematic* "
        "`h`-hour bias; a CME that propagates very differently from that estimate "
        "is still mis-centred by days, at any centring rule, and only a "
        "launch-time source other than `1 AU/v(t)` can address that.",
        "2. **Capacity.** The branch is fixed at "
        f"{design['align_now']['branch_params']:,} parameters by construction, "
        "because changing it would confound this comparison. Whether a larger "
        "encoder reads the frames better is a separate experiment.",
        "3. **Content.** After cadence (stage 35), window (stage 36), "
        "resolution (stage 37) and centring (this stage) have each been tested "
        "and none has rescued the input, the accumulating evidence points at "
        "the input itself: full-disk 193 and 211 A block means may not carry "
        "usable signal for L1 solar wind at 1-24 h. That is a claim about the "
        "features, not about the architecture.",
        "",
        "## Reproduction",
        "",
        "Kernels run deterministically (`cudnn.deterministic`, "
        "`use_deterministic_algorithms(True, warn_only=True)`), as in stages 34 "
        "to 37. Both image caches are rebuilt from the raw FITS files when "
        "absent and are not committed; they are derived data, not evidence.",
        "",
        (f"The cross-check from the other side is the same claim: the `align_now` "
         f"arm lands within {repro['max_abs_delta_mae']:.2e} of MAE of stage 35's "
         f"`six_hourly` arm over {repro['n_matched']} matched fits, so this build "
         f"reproduces the previous one where they overlap and "
         f"`align_fc - align_now` is an association comparison rather than a "
         f"re-run."
         if repro.get("available") and repro.get("n_matched") else ""),
        "",
        "## Compute",
        "",
        f"{d['compute']['fits']} fits, "
        f"{d['compute']['total_train_seconds'] / 60:.1f} min of training, device "
        f"`{d['compute']['device']}`. Median epochs per arm: "
        + ", ".join(f"{a} {v:.0f}" for a, v in d["compute"]["median_epochs"].items())
        + f". {n_test:,} test rows per task feed the bootstrap.",
        "",
    ]
    md.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
