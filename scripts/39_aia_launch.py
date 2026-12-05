"""Stage 39 - AIA launch-time association: an observed CME launch instead of
`1 AU / v(t)` (DEC-056).

Stages 34 to 38 closed cadence, temporal context, resolution and the systematic
`h`-hour centring bias. Stage 38's report left three limits open and named the
first of them as *stochastic association*: `tau` is still a point estimate built
from the speed measured at L1, so a CME that propagates differently from
`1 AU / v(t)` is mis-centred by days at any centring rule, and only a launch-time
source other than `1 AU/v(t)` can address that.

This stage supplies one. The DONKI CME catalogue carries WSA-ENLIL runs that
flag an Earth impact (`isEarthGB` / `isEarthMinorImpact`), each with the shock
arrival estimate, the model-completion time and the parent CME's launch. The
association is causal by construction: a row may use a run only if the run had
completed by the time the forecast is made (`modelCompletionTime <= t`) and the
eruption had been observed (`startTime <= t`).

Arms (one row set, exactly stages 35 to 38's):

  * ``tabular``      - the 64 tabular features, no imagery;
  * ``align_fc``     - ``fusion``, frame at ``t + h - 1 AU/v(t)``: stage 38's
                       arm, reproduced here as an anchor;
  * ``align_launch`` - ``fusion``, frame at the ENLIL CME launch where an
                       association exists, else ``t + h - 1 AU/v(t)``.

The fallback is stage 38's rule on purpose. It means
``align_launch - align_fc`` isolates the catalogue alone - the *stochastic*
half of association - instead of conflating it with the *systematic* shift
stage 38 already measured.

Artefacts
---------
  results/exp_26_aia_launch/aia_launch.csv
  results/exp_26_aia_launch/aia_launch.json
  reports/AIA_IMAGE_LAUNCH.md
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import aia_image as A  # noqa: E402
from vssc_sw.v2 import ceiling as C  # noqa: E402

SEEDS = (42, 43)
ARMS = ("tabular", "align_fc", "align_launch")
# Both image arms use the same model kind on purpose: identical parameter counts
# by construction, so the comparison cannot be explained by capacity.
ARMS_BY_KIND = {"tabular": "tabular", "align_fc": "fusion",
                "align_launch": "fusion"}
MAX_EPOCHS = 30
PATIENCE = 5
BATCH = 512
LR = 1e-3
DRAWS = 2000
# unchanged from stages 34 to 38, and for the same reason (DEC-048): a paired
# bootstrap on >50k rows resolves effects far below anything that matters.
FLOOR_PCT = 0.5
# The association half-window, in hours, around the target instant `t + h`.
# Symmetric because the sign of ENLIL's arrival error is not known in advance;
# chosen before the run and not swept (DEC-056).
WINDOW_H = 12.0

LABEL = {
    "flow_speed_kms": "Vsw",
    "proton_density_cm3": "Np",
    "b_field_mag_avg_nt": "|B|",
    "bz_gsm_nt": "Bz",
}


# ------------------------------------------------------------------ catalogue
def _ts(s):
    """Parse DONKI's `2010-10-30T20:00Z` / `...T20:00:00Z` / None."""
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


def _ns(values) -> np.ndarray:
    """UTC nanosecond timestamps as a positional naive `datetime64[ns]` array.

    Every timestamp in this stage means the same UTC instant, so dropping the
    tz after converting to UTC leaves the comparisons well defined and keeps
    them positional - a pandas index can never mis-align two arrays here.
    """
    x = pd.to_datetime(pd.Series(np.asarray(values)))
    if x.dt.tz is None:
        x = x.dt.tz_localize("UTC")
    x = x.dt.tz_convert("UTC").dt.tz_localize(None)
    return x.to_numpy("datetime64[ns]")


def load_enlil_arrivals(root: Path) -> tuple[pd.DataFrame, dict]:
    """Every DONKI WSA-ENLIL run that flags an Earth impact, plus its audit.

    One row per (launch, arrival, model-completion) triple, sorted by arrival.
    `launch` is the parent CME record's `startTime`, `arr` the run's
    `estimatedShockArrivalTime` - which for an Earth-flagged run is the Earth
    shock arrival, measured before this stage was written: transit
    p5/median/p95 = 57.8 / 80.6 / 113.0 h, against 7.5 h for `time21_5`, the
    21.5 R_sun coronagraph crossing, which is a different quantity - and `done`
    the run's `modelCompletionTime`, i.e. the instant the prediction exists.

    The audit accounts for every Earth-flagged row in the catalogue, because a
    headline count that does not reconcile with the input is an error, not a
    detail: 786 flagged -> 1 whose arrival precedes its own launch (physically
    impossible, dropped) -> 785 -> 17 exact (launch, arrival, completion)
    duplicates -> 768 distinct runs. The duplicate rows are repeated listings of
    one run, so dropping them changes no information; the arrival-vs-launch
    drop removes one record and is reported rather than silently applied.
    """
    rows: list[dict] = []
    audit = {"earth_flagged": 0, "parent_launch_missing": 0,
             "arrival_missing": 0, "completion_missing": 0,
             "arrival_not_after_launch": 0, "exact_duplicates": 0,
             # anomalies that are *not* filtered: they do not break causality
             # (the gate is `done <= t` and `launch <= t` at the forecast
             # instant, both of which these rows still satisfy), so dropping
             # them would silently change the frame the probe registered. They
             # are counted and reported instead.
             "completion_not_after_launch": 0,
             "completion_after_arrival": 0}
    for f in sorted(root.glob("*.json")):
        try:
            recs = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        for r in recs or []:
            launch = _ts(r.get("startTime"))
            if launch is None:
                audit["parent_launch_missing"] += 1
                continue
            for a in r.get("cmeAnalyses") or []:
                for e in a.get("enlilList") or []:
                    if not (e.get("isEarthGB") or e.get("isEarthMinorImpact")):
                        continue
                    audit["earth_flagged"] += 1
                    arr = _ts(e.get("estimatedShockArrivalTime"))
                    done = _ts(e.get("modelCompletionTime"))
                    if arr is None:
                        audit["arrival_missing"] += 1
                        continue
                    if done is None:
                        audit["completion_missing"] += 1
                        continue
                    if arr <= launch:
                        audit["arrival_not_after_launch"] += 1
                        continue
                    rows.append({"launch": launch, "arr": arr, "done": done})
    if not rows:
        raise SystemExit(f"[39] no Earth-flagged ENLIL arrivals under {root}")
    n_before = len(rows)
    df = pd.DataFrame(rows).drop_duplicates(subset=["launch", "arr", "done"])
    audit["exact_duplicates"] = n_before - len(df)
    audit["distinct_runs"] = int(len(df))
    # Counted after dedup so a repeated listing cannot be counted twice. These
    # are properties of the retained frame, not filters on it.
    d_ns = _ns(df["done"])
    l_ns = _ns(df["launch"])
    a_ns = _ns(df["arr"])
    audit["completion_not_after_launch"] = int((d_ns <= l_ns).sum())
    audit["completion_after_arrival"] = int((d_ns > a_ns).sum())
    # `parent_launch_missing` is deliberately absent from the sum: those
    # records are skipped before the Earth flag is ever read, so they cannot
    # contribute to `earth_flagged` in the first place.
    audit["reconciles"] = bool(
        audit["earth_flagged"]
        == audit["arrival_missing"] + audit["completion_missing"]
        + audit["arrival_not_after_launch"] + audit["exact_duplicates"]
        + audit["distinct_runs"])
    return df.sort_values("arr").reset_index(drop=True), audit


def association(t_ns: np.ndarray, tgt_ns: np.ndarray, arrivals: pd.DataFrame,
                window_h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row catalogue association: window on the target, rules at `t`.

    Returns ``(launch, known, ambiguous)`` where ``launch`` is the nearest ENLIL
    arrival's CME launch (NaT where the window is empty), ``known`` marks the
    rows satisfying both causality rules, and ``ambiguous`` marks the known rows
    with more than one arrival inside the window - the nearest is taken and the
    count is reported rather than hidden.

    Two instants, deliberately separate. ``tgt_ns`` is ``t + horizon_h``, the
    plasma being forecast, and that is where the +-`window_h` window on the
    estimated shock arrival sits; ``t_ns`` is when the forecast is made, and
    both knowability rules are judged there. Conflating them - as a single
    argument would - would silently test ``modelCompletionTime <= t + h`` and
    admit runs that had not completed when the forecast was made. This is the
    probe's own rule (`probe_39h`), reproduced here so the coverage this stage
    reports is the coverage that was pre-registered.
    """
    n = len(t_ns)
    if len(arrivals) == 0:
        return (np.full(n, np.datetime64("NaT"), "datetime64[ns]"),
                np.zeros(n, dtype=bool), np.zeros(n, dtype=bool))

    right = pd.DataFrame({
        "arr": _ns(arrivals["arr"]),
        "launch": _ns(arrivals["launch"]),
        "done": _ns(arrivals["done"]),
    }).sort_values("arr", kind="mergesort")

    left = pd.DataFrame({"row": np.arange(n), "tgt": tgt_ns})
    left = left.sort_values("tgt", kind="mergesort")
    m = pd.merge_asof(left, right, left_on="tgt", right_on="arr",
                      # explicit unit: `Timedelta(hours=...)` goes through
                      # NumPy's generic timedelta unit, which is deprecated
                      tolerance=pd.Timedelta(window_h, unit="h"),
                      direction="nearest")
    m = m.sort_values("row", kind="mergesort")

    launch = m["launch"].to_numpy("datetime64[ns]")
    done = m["done"].to_numpy("datetime64[ns]")
    hit = ~np.isnat(launch)
    # both rules must hold, and both at t: the prediction existed when the
    # forecast was made, and the eruption had been observed by then.
    known = hit & (done <= t_ns) & (launch <= t_ns)

    # how many arrivals lie strictly inside the window (the ambiguity count),
    # the window being the one on the target instant
    arr = right["arr"].to_numpy("datetime64[ns]")
    step = np.timedelta64(int(round(window_h * 60)), "m")
    lo, hi = tgt_ns - step, tgt_ns + step
    cnt = (np.searchsorted(arr, hi, side="right")
           - np.searchsorted(arr, lo, side="left"))
    ambiguous = known & (cnt > 1)
    return launch, known, ambiguous


def instant_image_index(instants: np.ndarray, img_dates: np.ndarray,
                        tolerance_days: float = A.TOLERANCE_DAYS) -> np.ndarray:
    """Latest frame at or before each instant, else -1.

    Byte-for-byte the same `merge_asof(direction="backward")` path as
    `aia_image.causal_image_index`, minus the `1 AU / v(t)` term: only the
    instant differs, so any difference between the arms is the instant.
    """
    left = pd.DataFrame({"row": np.arange(len(instants)),
                         "img_date": pd.to_datetime(instants)})
    left = left.sort_values("img_date", kind="mergesort")
    right_dates = pd.to_datetime(np.asarray(img_dates).astype("datetime64[ns]"))
    right = pd.DataFrame({"img_date": right_dates,
                          "idx": np.arange(len(img_dates))})
    merged = pd.merge_asof(left, right, on="img_date", direction="backward",
                           tolerance=pd.Timedelta(tolerance_days, unit="D"))
    merged = merged.sort_values("row", kind="mergesort")
    idx = merged["idx"].to_numpy()
    return np.where(np.isnan(idx), -1, idx).astype(np.int64)


def launch_image_index(t_ns: np.ndarray, speed: np.ndarray,
                       img_dates: np.ndarray, arrivals: pd.DataFrame,
                       horizon_h: float, window_h: float = WINDOW_H
                       ) -> dict:
    """``(idx_launch, idx_fc, known, ambiguous, base, launch)`` for one horizon.

    ``base`` is stage 38's instant (``t + h - 1 AU/v(t)``) with no association
    at all, computed in the same pass so the two arms differ only where the
    catalogue fires. Where it does fire, ``idx_launch`` reads the frame at or
    before the observed launch instant; everywhere else the two are identical by
    construction.
    """
    t = pd.to_datetime(t_ns)
    v = np.maximum(np.nan_to_num(np.asarray(speed, dtype=float), nan=400.0), 50.0)
    # the same expression stage 38 uses (days, not hours): the two round-trip
    # through a different unit, and a 1 ns difference in `base` could flip an
    # anchor row, so the arithmetic is copied rather than re-derived
    tau = pd.to_timedelta(A.AU_KM / v / 86400.0, unit="D")
    base = (t - tau + pd.to_timedelta(horizon_h, unit="h")).to_numpy("datetime64[ns]")
    # the window sits on the plasma being forecast; the rules sit at `t`
    tgt = (t + pd.to_timedelta(horizon_h, unit="h")).to_numpy("datetime64[ns]")

    launch, known, ambiguous = association(t_ns, tgt, arrivals, window_h)
    inst = np.where(known, launch, base)
    return {
        "idx_launch": instant_image_index(inst, img_dates),
        "idx_fc": instant_image_index(base, img_dates),
        "known": known,
        "ambiguous": ambiguous,
        "base": base,
        "launch": launch,
        "inst": inst,
    }


# ---------------------------------------------------------------------- model
def _standardise_inplace(images: np.ndarray, used: np.ndarray) -> np.ndarray:
    """Per-channel z-score from the frames `align_fc`'s training rows use.

    Deliberately the transform stage 38 used - the *current* alignment's own
    training frame set - so that stage 39's `align_fc` arm reproduces stage 38
    bit for bit, and so both image arms of this stage are scored against
    identical statistics. The transform is fixed before either arm is fitted.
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
        "pred": pred,
        "y_true": y_true,
    }


def _comparison(res: dict, a: str, b: str, param: str, h: int) -> dict:
    """b - a on the mean-of-seeds absolute error, in the stage-34..38 shape."""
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
    which instant they read, so the capacity half of that claim is measured from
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


def _stage38_module():
    """Stage 38's script, loaded only to cross-check the anchor index."""
    import importlib.util

    p = ROOT / "scripts" / "38_aia_association.py"
    spec = importlib.util.spec_from_file_location("stage38_anchor", p)
    if spec is None or spec.loader is None:
        raise SystemExit(f"[39] cannot load the stage-38 anchor from {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    P = paths()
    ddir = P["processed"] / "v2"
    daily = P["processed"] / "aia_images_64.npz"
    six64 = P["processed"] / "aia_images_6h_64.npz"
    out = P["results"] / "exp_26_aia_launch"
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 39 - AIA launch-time association: observed CME launch vs "
          "1 AU/v(t) (DEC-056)", flush=True)
    print("=" * 70, flush=True)

    for cache, roots, name, px in (
        (daily, {193: Path(P["aia_193"]), 211: Path(P["aia_211"])}, "daily", 64),
        (six64, {193: Path(P["aia_193_6h"]), 211: Path(P["aia_211_6h"])},
         "6-hourly 64 px", 64),
    ):
        if not cache.exists():
            print(f"[39] {name} cache missing; building it from "
                  f"{list(roots.values())}", flush=True)
            made = A.build_cache(roots, cache, pixels=px)
            print(f"[39] built {made['n_frames']} frames, cadence "
                  f"{made['cadence_hours']} h, {made['first']} -> {made['last']}, "
                  f"{made['shape']}, {made['bytes'] / 1e6:.1f} MB", flush=True)

    man = json.loads((ddir / "manifest_core.json").read_text(encoding="utf-8"))
    cols = list(man["feature_cols"])

    d_dates, _ = A.load_cache(daily)
    s_dates, s_images = A.load_cache(six64)
    print(f"[39] daily cache    : {len(d_dates)} frames {d_dates[0]} -> {d_dates[-1]}",
          flush=True)
    print(f"[39] 6-hourly cache : {len(s_dates)} frames {s_dates[0]} -> {s_dates[-1]} "
          f"{s_images.shape}", flush=True)

    arrivals, cat_audit = load_enlil_arrivals(
        ROOT / "data" / "raw" / "donki" / "CME")
    if not cat_audit["reconciles"]:
        raise SystemExit(f"[39] catalogue audit does not reconcile: {cat_audit}")
    print(f"[39] catalogue audit: {cat_audit['earth_flagged']} earth-flagged -> "
          f"{cat_audit['arrival_not_after_launch']} arrival-before-launch -> "
          f"{cat_audit['exact_duplicates']} exact duplicates -> "
          f"{cat_audit['distinct_runs']} distinct runs", flush=True)
    transit_h = (_ns(arrivals["arr"]).astype("int64")
                 - _ns(arrivals["launch"]).astype("int64")) / 3.6e12
    lead_h = (_ns(arrivals["arr"]).astype("int64")
              - _ns(arrivals["done"]).astype("int64")) / 3.6e12
    run_h = (_ns(arrivals["done"]).astype("int64")
             - _ns(arrivals["launch"]).astype("int64")) / 3.6e12
    print(f"[39] ENLIL Earth arrivals: {len(arrivals)} "
          f"({arrivals['arr'].min()} .. {arrivals['arr'].max()})", flush=True)
    print(f"[39] transit h p5/med/p95 {np.percentile(transit_h, 5):.1f}/"
          f"{np.median(transit_h):.1f}/{np.percentile(transit_h, 95):.1f}; "
          f"prediction lead h med {np.median(lead_h):.1f} "
          f"({100.0 * float((lead_h > 0).mean()):.1f} % available before arrival); "
          f"run completes {np.median(run_h):.1f} h after launch", flush=True)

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
        print(f"[39] {name}: {len(df):,} rows, daily {float((v['idx_d'] >= 0).mean()):.4f}, "
              f"current {float((v['idx_now'] >= 0).mean()):.4f}", flush=True)

    # The row set of stages 35, 36, 37 and 38 exactly. Neither `align_fc` nor
    # `align_launch` takes part in this rule, so the population is fixed before
    # any arm is fitted and the anchors can be checked.
    keep = {k: np.flatnonzero((v["idx_d"] >= 0) & (v["idx_now"] >= 0))
            for k, v in splits.items()}
    n_kept = {k: int(len(v)) for k, v in keep.items()}
    n_dropped = {k: int(len(splits[k]["df"]) - len(keep[k])) for k in splits}
    print(f"[39] rows kept: {n_kept} (dropped {n_dropped})", flush=True)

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

    t_all = _ns(pd.concat([splits[k]["df"]["timestamp_utc"]
                           for k in ("train", "val", "test")], ignore_index=True))
    speed_all = np.concatenate([splits[k]["speed"]
                                for k in ("train", "val", "test")])
    tau_all = A.AU_KM / np.maximum(np.nan_to_num(speed_all, nan=400.0), 50.0) / 3600.0
    min_tau_h = float(tau_all.min())
    max_h = int(max(C.HORIZONS))
    causal_tau = bool(min_tau_h > max_h)
    print(f"[39] min tau {min_tau_h:.1f} h > max horizon {max_h} h -> "
          f"causal={causal_tau}", flush=True)
    if not causal_tau:
        raise SystemExit(
            f"[39] tau ({min_tau_h:.1f} h) does not exceed the {max_h} h horizon "
            "on every row, so t + h - tau would read a future frame")

    # ---- the two indexes, one pass per horizon ----------------------------
    idx_fc: dict[int, np.ndarray] = {}
    idx_launch: dict[int, np.ndarray] = {}
    known_by_h: dict[int, np.ndarray] = {}
    assoc_stats: dict[str, dict] = {}
    max_inst_offset_h = -np.inf
    anchor_max_delta = 0
    anchor_checked = False
    m38 = _stage38_module()

    for h in C.HORIZONS:
        a = launch_image_index(t_all, speed_all, s_dates, arrivals, float(h))

        # The instant actually read must never be later than the forecast time:
        # for associated rows that is `launch <= t`, for the rest `t + h - tau`.
        offset_h = (a["inst"].astype("int64") - t_all.astype("int64")) / 3.6e12
        max_inst_offset_h = max(max_inst_offset_h, float(offset_h.max()))
        if offset_h.max() > 0.0:
            raise SystemExit(
                f"[39] h={h}: {int((offset_h > 0).sum())} rows read an instant "
                "after t - the association reads the future")

        # A stage-38 cross-check on the anchor index, before any fit is spent:
        # `align_fc` must be stage 38's `align_fc`, element for element.
        ref = np.concatenate([
            m38.corrected_image_index(splits[k]["df"]["timestamp_utc"],
                                      splits[k]["speed"], s_dates, float(h))
            for k in ("train", "val", "test")])
        delta = int((ref != a["idx_fc"]).sum())
        anchor_max_delta = max(anchor_max_delta, delta)
        anchor_checked = True
        if delta:
            raise SystemExit(f"[39] h={h}: {delta} rows differ from stage 38's "
                             "corrected index, so align_fc is not an anchor")

        # A launch instant with no frame inside the 7-day tolerance falls back
        # to the current instant, exactly as stage 38 did; counted, not absorbed.
        idx_f = a["idx_fc"].copy()
        idx_l = a["idx_launch"].copy()
        bad_f = (idx_f < 0) & kept_any
        bad_l = (idx_l < 0) & kept_any
        idx_f[bad_f] = idx_now[bad_f]
        idx_l[bad_l] = idx_now[bad_l]

        known = a["known"]
        cov = known & kept_any
        n_cov = int(cov.sum())
        n_amb = int((a["ambiguous"] & kept_any).sum())
        sel = np.flatnonzero(cov)
        shift = ((a["launch"][sel].astype("int64")
                  - a["base"][sel].astype("int64")) / 3.6e12) if len(sel) \
            else np.array([0.0])
        differs = float((idx_l[sel] != idx_f[sel]).mean()) if len(sel) else 0.0
        both = kept_any & (idx_l >= 0) & (idx_f >= 0)
        moved_pct = float((idx_l[both] != idx_f[both]).mean())

        idx_fc[h] = idx_f
        idx_launch[h] = idx_l
        known_by_h[h] = known
        assoc_stats[str(h)] = {
            "coverage": n_cov,
            "coverage_pct": 100.0 * n_cov / max(int(kept_any.sum()), 1),
            "ambiguous": n_amb,
            "ambiguous_pct": 100.0 * n_amb / max(n_cov, 1),
            "shift_p10_h": float(np.percentile(shift, 10)),
            "shift_median_h": float(np.median(shift)),
            "shift_p90_h": float(np.percentile(shift, 90)),
            "frame_differs_pct": 100.0 * differs,
            "rows_moved_pct": moved_pct,
            "fallbacks": int(bad_l.sum()),
            "fallbacks_fc": int(bad_f.sum()),
            "no_association": int((kept_any & ~known).sum()),
        }
        s = assoc_stats[str(h)]
        print(f"[39] h={h:>2} h: coverage {n_cov:,} ({s['coverage_pct']:.1f} % of "
              f"kept), ambiguous {s['ambiguous_pct']:.1f} %, shift h p10 "
              f"{s['shift_p10_h']:+.1f} / med {s['shift_median_h']:+.1f} / p90 "
              f"{s['shift_p90_h']:+.1f}, frame differs {s['frame_differs_pct']:.1f} % "
              f"of covered ({s['rows_moved_pct']:.1%} of kept), "
              f"{s['fallbacks']} fallback(s)", flush=True)

    total_fallbacks = int(sum(v["fallbacks"] for v in assoc_stats.values()))
    n_index_values = int(kept_any.sum() * len(C.HORIZONS))
    print(f"[39] launch-index fallbacks {total_fallbacks} of {n_index_values:,} "
          f"index values ({100.0 * total_fallbacks / n_index_values:.4f} %); "
          f"max instant offset vs t {max_inst_offset_h:+.1f} h", flush=True)
    if not anchor_checked:
        raise SystemExit("[39] the stage-38 anchor index was never compared")

    _standardise_inplace(s_images, np.unique(idx_now[tr]))
    print(f"[39] tabular {x_tab.shape}, images {s_images.shape}", flush=True)

    # Each shape is built from its own arm's declared kind, so this comparison
    # is not the template's tautology (`_model_shape("fusion")` against itself):
    # it fires if `ARMS_BY_KIND` ever puts different kinds under the two image
    # arms, which is exactly the condition that would turn this into a capacity
    # comparison rather than an alignment one.
    m_fc = _model_shape(ARMS_BY_KIND["align_fc"])
    m_lau = _model_shape(ARMS_BY_KIND["align_launch"])
    if m_fc["total_params"] != m_lau["total_params"]:
        raise SystemExit(
            f"[39] parameter counts differ ({m_fc['total_params']} vs "
            f"{m_lau['total_params']}): the launch-time ablation would be a "
            "capacity comparison, which DEC-056 forbids")
    if ARMS_BY_KIND["align_fc"] != ARMS_BY_KIND["align_launch"]:
        raise SystemExit("[39] the two image arms must share a model kind")
    print(f"[39] params: both image arms {m_fc['total_params']} "
          f"(branch {m_fc['branch_params']}, stride {m_fc['first_stride']})",
          flush=True)

    # ---- the row set must not have moved relative to stages 35-38 ----------
    for prev_rel in ("exp_25_aia_association/aia_association.json",
                     "exp_24_aia_resolution/aia_resolution.json"):
        prev = P["results"] / prev_rel
        if prev.exists():
            expect = json.loads(prev.read_text(encoding="utf-8"))["rows"]["kept"]
            if expect != n_kept:
                raise SystemExit(f"[39] row set {n_kept} != {prev_rel} {expect}")
            print(f"[39] row set matches {prev_rel}: {n_kept}", flush=True)
            break

    rows: list[dict] = []
    for_vs_tab: dict[str, dict] = {}
    for_vs_fc: dict[str, dict] = {}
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

            idx_f, idx_l = idx_fc[h], idx_launch[h]
            res: dict[str, list[dict]] = {a: [] for a in ARMS}
            for seed in SEEDS:
                for arm in ARMS:
                    idx = idx_l if arm == "align_launch" else (
                        idx_f if arm == "align_fc" else idx_now)
                    r = _fit_arm(arm, x_tab, y_res, cur, idx, tr, va, te,
                                 s_images, seed)
                    res[arm].append(r)
                    rows.append({"task": task, "param": param, "horizon_h": h,
                                 **{k: v for k, v in r.items()
                                    if k not in ("err", "pred", "y_true")}})
                    print(f"[39] {task:<24} {arm:<13} seed {seed} "
                          f"MAE {r['test_MAE']:.4f} R2 {r['test_R2']:+.4f} "
                          f"({r['epochs']} ep, {r['train_seconds']:.0f}s)", flush=True)

            c_tab = _comparison(res, "tabular", "align_launch", param, h)
            c_fc = _comparison(res, "align_fc", "align_launch", param, h)
            for_vs_tab[task] = dict(c_tab)
            for_vs_fc[task] = dict(c_fc)

            # Mechanism reading, declared in advance in DEC-056: MAE and R2 on
            # the covered test rows only. Descriptive - the verdict below is
            # always the all-rows one, because coverage is a minority of rows
            # and a subset verdict would be a different question.
            cov_te = known_by_h[h][te]
            e_fc = np.mean([r["err"] for r in res["align_fc"]], axis=0)
            e_lau = np.mean([r["err"] for r in res["align_launch"]], axis=0)
            p_fc = np.mean([r["pred"] for r in res["align_fc"]], axis=0)
            p_lau = np.mean([r["pred"] for r in res["align_launch"]], axis=0)
            yt = res["align_fc"][0]["y_true"]
            subset = {
                "n_test_covered": int(cov_te.sum()),
                "mae_align_fc": float(e_fc[cov_te].mean()) if cov_te.any() else None,
                "mae_align_launch": float(e_lau[cov_te].mean())
                if cov_te.any() else None,
                "delta_mae": float((e_lau - e_fc)[cov_te].mean())
                if cov_te.any() else None,
                "r2_align_fc": float(A.r2(yt[cov_te], p_fc[cov_te]))
                if cov_te.any() else None,
                "r2_align_launch": float(A.r2(yt[cov_te], p_lau[cov_te]))
                if cov_te.any() else None,
            }

            per_task[task] = {
                "param": param, "horizon_h": h, "n_test": int(len(te)),
                "mae_tabular": float(np.mean([r["test_MAE"] for r in res["tabular"]])),
                "mae_align_fc": float(np.mean([r["test_MAE"] for r in res["align_fc"]])),
                "mae_align_launch": float(
                    np.mean([r["test_MAE"] for r in res["align_launch"]])),
                "r2_tabular": float(np.mean([r["test_R2"] for r in res["tabular"]])),
                "r2_align_fc": float(np.mean([r["test_R2"] for r in res["align_fc"]])),
                "r2_align_launch": float(
                    np.mean([r["test_R2"] for r in res["align_launch"]])),
                "align_launch_vs_tabular": {k: c_tab[k] for k in
                                            ("delta_mae", "ci95", "significant",
                                             "favours")},
                "align_launch_vs_align_fc": {k: c_fc[k] for k in
                                             ("delta_mae", "ci95", "significant",
                                              "favours")},
                "epochs": {a: float(np.mean([r["epochs"] for r in res[a]]))
                           for a in ARMS},
                "covered_subset": subset,
            }
            pt = per_task[task]
            print(f"[39] {task:<24} tab {pt['mae_tabular']:.4f} | fc "
                  f"{pt['mae_align_fc']:.4f} | lau {pt['mae_align_launch']:.4f} || "
                  f"lau-tab {c_tab['delta_mae']:+.4f} ({c_tab['favours']}) | "
                  f"lau-fc {c_fc['delta_mae']:+.4f} ({c_fc['favours']}) | "
                  f"covered {subset['n_test_covered']}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(out / "aia_launch.csv", index=False)

    # Stage 38's `tabular` and `align_fc` arms are this stage's anchors: same
    # rows, same frames, same standardisation, same code path. Measuring the
    # agreement is what makes `align_launch - align_fc` a catalogue comparison
    # rather than a re-run of arms that had quietly drifted.
    repro: dict = {"available": False, "arms": [], "n_matched": 0,
                   "max_abs_delta_mae": None}
    prev = P["results"] / "exp_25_aia_association" / "aia_association.csv"
    if prev.exists():
        old = pd.read_csv(prev)
        for arm in ("tabular", "align_fc"):
            o = old[old["arm"] == arm][["task", "seed", "test_MAE"]]
            n = table[table["arm"] == arm][["task", "seed", "test_MAE"]]
            merged = n.merge(o, on=["task", "seed"], suffixes=("_now", "_stage38"))
            delta = (merged["test_MAE_now"] - merged["test_MAE_stage38"]).abs()
            entry = {"arm": arm, "vs": f"stage-38 {arm}",
                     "n_matched": int(len(merged)),
                     "max_abs_delta_mae": float(delta.max()) if len(delta) else None,
                     "median_abs_delta_mae": float(delta.median()) if len(delta) else None}
            repro["arms"].append(entry)
            if len(merged):
                print(f"[39] {arm} arm vs stage-38 {arm}: {len(merged)} matched "
                      f"fits, max |dMAE| {entry['max_abs_delta_mae']:.2e}", flush=True)
        repro["n_matched"] = int(sum(a["n_matched"] for a in repro["arms"]))
        mx = [a["max_abs_delta_mae"] for a in repro["arms"]
              if a["max_abs_delta_mae"] is not None]
        repro["max_abs_delta_mae"] = float(max(mx)) if mx else None
        repro["source"] = str(prev.relative_to(ROOT))
        repro["index_max_rows_differing"] = int(anchor_max_delta)
        repro["available"] = bool(repro["arms"]) and all(
            a["n_matched"] == 40 for a in repro["arms"])

    cmp_tab = A.classify(for_vs_tab, FLOOR_PCT, better="align_launch",
                         base="tabular")
    cmp_fc = A.classify(for_vs_fc, FLOOR_PCT, better="align_launch",
                        base="align_fc")
    mt_tab, mt_fc = cmp_tab["materiality"], cmp_fc["materiality"]
    print(f"[39] align_launch vs tabular: {mt_tab['n_wins']} material win(s), "
          f"{mt_tab['n_losses']} material loss(es)", flush=True)
    print(f"[39] align_launch vs align_fc: {mt_fc['n_wins']} material win(s), "
          f"{mt_fc['n_losses']} material loss(es)", flush=True)
    for tag, blk in (("tabular", cmp_tab), ("align_fc", cmp_fc)):
        print(f"[39] vs {tag} verdicts: " + ", ".join(
            f"{LABEL.get(p, p)} {v['verdict_material']} "
            f"({v['material_wins']}w/{v['material_losses']}l)"
            for p, v in _verdicts(blk).items()), flush=True)
    for task, pt in per_task.items():
        pt["pct_vs_tabular"] = for_vs_tab[task]["pct_delta"]
        pt["material_vs_tabular"] = for_vs_tab[task]["material"]
        pt["pct_vs_align_fc"] = for_vs_fc[task]["pct_delta"]
        pt["material_vs_align_fc"] = for_vs_fc[task]["material"]

    doc = {
        "stage": 39,
        "decision": "DEC-056",
        "design": {
            "question": ("stages 34 to 38 still estimate the source instant as "
                         "1 AU/v(t), a point estimate from the speed at L1; does "
                         "an observed CME launch time from the DONKI WSA-ENLIL "
                         "catalogue rescue the image input?"),
            "arms": {
                "tabular": "64 features, no imagery",
                "align_fc": ("fusion, frame at t + h - 1 AU/v(t); stage 38's "
                             "arm, reproduced here as an anchor"),
                "align_launch": ("fusion, frame at the ENLIL CME launch where "
                                 "an association exists, else t + h - "
                                 "1 AU/v(t)"),
            },
            "row_rule": ("a row is kept if a daily frame and a current-alignment "
                         "frame both exist, which is exactly the row set of "
                         "stages 35 to 38; neither image index takes part in "
                         "the rule"),
            "target": ("all arms predict the residual y - current value and add "
                       "it back before scoring, as stages 14 and 34-38 do"),
            "seeds": list(SEEDS), "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
            "batch": BATCH, "lr": LR,
            "floor_pct": FLOOR_PCT,
            "align_fc": m_fc, "align_launch": m_lau,
            "arms_list": list(ARMS),
            "alignment_fc": ("latest frame at or before t + h - 1 AU / v(t), "
                             "7-day tolerance; this is the fallback"),
            "alignment_launch": (f"latest frame at or before the ENLIL CME "
                                 f"launch, +-{WINDOW_H:.0f} h association window "
                                 f"on t + h, 7-day tolerance"),
            "association_rules": ("both must hold: modelCompletionTime <= t (the "
                                  "prediction existed when the forecast was made) "
                                  "and startTime <= t (the eruption had been "
                                  "observed); otherwise the fallback is used"),
            "standardisation": ("z-score from align_fc's own training frames - "
                                "the transform stage 38 used - so align_fc "
                                "reproduces stage 38 and both arms share it"),
            "comparisons": {"align_launch_vs_tabular":
                            "does imagery help once the source instant is the "
                            "observed launch rather than a point estimate?",
                            "align_launch_vs_align_fc":
                            "is the stochastic error in tau what was missing?"},
            "significance": f"paired moving-block bootstrap, 24 h blocks, {DRAWS} draws",
        },
        "catalogue": {
            "source": "data/raw/donki/CME",
            "selector": "isEarthGB or isEarthMinorImpact",
            "n_arrivals": int(len(arrivals)),
            "audit": cat_audit,
            "arrival_first": str(arrivals["arr"].min()),
            "arrival_last": str(arrivals["arr"].max()),
            "transit_h": {"p5": float(np.percentile(transit_h, 5)),
                          "median": float(np.median(transit_h)),
                          "p95": float(np.percentile(transit_h, 95))},
            "prediction_lead_h": {"p5": float(np.percentile(lead_h, 5)),
                                  "median": float(np.median(lead_h)),
                                  "p95": float(np.percentile(lead_h, 95))},
            "prediction_available_before_arrival_pct":
                float(100.0 * (lead_h > 0).mean()),
            "run_hours_after_launch_median": float(np.median(run_h)),
            "window_h": WINDOW_H,
        },
        "association": {
            "horizons_h": [int(h) for h in C.HORIZONS],
            "causal_all_horizons": bool(max_inst_offset_h <= 0.0),
            "max_inst_offset_h": float(max_inst_offset_h),
            "min_tau_h": min_tau_h,
            "max_horizon_h": max_h,
            "per_horizon": assoc_stats,
            "coverage_pct_min": min(v["coverage_pct"] for v in assoc_stats.values()),
            "coverage_pct_max": max(v["coverage_pct"] for v in assoc_stats.values()),
            "ambiguous_pct_max": max(v["ambiguous_pct"] for v in assoc_stats.values()),
            "frame_differs_pct_max": max(v["frame_differs_pct"]
                                         for v in assoc_stats.values()),
            "shift_median_h_max_abs": max(abs(v["shift_median_h"])
                                          for v in assoc_stats.values()),
            "fallbacks_total": total_fallbacks,
            "index_values": n_index_values,
            "fallback_pct": 100.0 * total_fallbacks / n_index_values,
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
        "align_launch_vs_tabular": cmp_tab,
        "align_launch_vs_align_fc": cmp_fc,
        "compute": {
            "device": table["device"].iloc[0],
            "fits": int(len(table)),
            "total_train_seconds": float(table["train_seconds"].sum()),
            "median_epochs": {a: float(table[table["arm"] == a]["epochs"].median())
                              for a in ARMS},
        },
    }
    A.write_json(out / "aia_launch.json", doc)
    _write_report(doc, P["reports"] / "AIA_IMAGE_LAUNCH.md")
    print(f"[39] wrote {out / 'aia_launch.json'}", flush=True)
    print(f"[39] wrote {P['reports'] / 'AIA_IMAGE_LAUNCH.md'}", flush=True)
    print("STAGE 39 OK", flush=True)
    return 0


# ------------------------------------------------------------------- reporting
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


def _summary(mt: dict, n_tasks: int) -> str:
    bit = (f"; largest loss {mt['max_loss_pct']:+.2f} % of MAE"
           if mt["n_losses"] else "")
    return (f"Across all {n_tasks} tasks: **{mt['n_wins']} material wins, "
            f"{mt['n_losses']} material losses**{bit}.")


def _headline(mt_tab: dict, mt_fc: dict, kept_tab: str, kept_fc: str,
              rej_tab: str, rej_fc: str, n_tasks: int) -> str:
    """The verdict sentence, chosen from the measured counts and nothing else."""
    if kept_tab and kept_fc:
        return (
            "So the observed launch rescues the image input: with rows, branch "
            "and seeds held fixed, replacing the point estimate with the "
            f"observed launch beats it on {mt_fc['n_wins']} of {n_tasks} tasks "
            f"by a material amount and loses {mt_fc['n_losses']}, which keeps "
            f"{kept_fc} for the source instant, and against the tabular "
            f"baseline the same arm wins {mt_tab['n_wins']} and loses "
            f"{mt_tab['n_losses']}, which keeps {kept_tab}."
        )
    if kept_tab:
        return (
            "So the observed launch carries the image input past the tabular "
            "baseline but is not itself what does the work: with rows, branch "
            "and seeds held fixed it beats the point estimate on "
            f"{mt_fc['n_wins']} of {n_tasks} tasks and loses "
            f"{mt_fc['n_losses']}, so no parameter reaches the two-win "
            f"threshold against the point estimate, while against tabular it "
            f"wins {mt_tab['n_wins']} and loses {mt_tab['n_losses']}, which "
            f"keeps {kept_tab}."
        )
    if kept_fc:
        # Imagery is still rejected against tabular here, so the catalogue
        # cannot be described as carrying the image input anywhere: what it
        # improves is one image arm relative to the other.
        return (
            "So the observed launch helps the image arm without rescuing it: "
            "with rows, branch and seeds held fixed, replacing the point "
            f"estimate with the observed launch beats it on {mt_fc['n_wins']} "
            f"of {n_tasks} tasks by a material amount and loses "
            f"{mt_fc['n_losses']}, which keeps {kept_fc} for the source "
            f"instant. Against the tabular baseline the same arm wins "
            f"{mt_tab['n_wins']} and loses {mt_tab['n_losses']}, so imagery "
            "with the observed launch is still rejected."
        )
    if mt_fc["n_wins"] > 0:
        # A win count on its own does not say which way the arm went: 2 wins and
        # 0 losses is a partial repair, while 1 win and 2 losses is the arm
        # coming out behind the anchor. The sentence has to follow the counts.
        if mt_fc["n_losses"] > mt_fc["n_wins"]:
            return (
                "So the observed launch moves the point estimate in both "
                "directions and comes out behind: with rows, branch and seeds "
                f"held fixed it improves {mt_fc['n_wins']} of {n_tasks} tasks "
                f"by a material amount against the point estimate and loses "
                f"{mt_fc['n_losses']}, so no parameter reaches the two-win "
                "threshold and nothing is kept - the observed launch is not a "
                "better source than the point estimate on these rows. Against "
                f"the tabular baseline the same arm wins "
                f"{mt_tab['n_wins']} and loses {mt_tab['n_losses']}."
            )
        return (
            "So the observed launch removes part of the damage without "
            "repairing it: with rows, branch and seeds held fixed it improves "
            f"{mt_fc['n_wins']} of {n_tasks} tasks by a material amount "
            f"against the point estimate and loses {mt_fc['n_losses']}, but no "
            "parameter reaches the two-win threshold, so nothing is kept. "
            f"Against the tabular baseline the same arm wins "
            f"{mt_tab['n_wins']} and loses {mt_tab['n_losses']}."
        )
    if mt_tab["n_wins"] > 0:
        return (
            "So the observed launch is material only against the tabular "
            "baseline, never against the point estimate: holding rows and "
            f"capacity fixed it moves {mt_tab['n_wins']} tasks by a material "
            f"amount against tabular and loses {mt_tab['n_losses']}, while "
            f"against the point estimate it moves {mt_fc['n_wins']} and loses "
            f"{mt_fc['n_losses']}, so the stochastic error in tau is not what "
            "was missing."
        )
    if mt_tab["n_losses"] or mt_fc["n_losses"]:
        return (
            "So both readings are negative. Supplying the observed launch "
            "instead of the point estimate does not beat the tabular baseline "
            "and it does not beat the point estimate either: the stochastic "
            "half of association stage 38 left open is tested here and does "
            f"not hold. The parameters whose material effects exist at all are "
            f"{rej_tab or rej_fc or 'none'}, and they are losses rather than "
            "wins."
        )
    return (
        "So both readings are flat: no task moves by a material amount in "
        "either comparison, so replacing the point estimate with the observed "
        "launch on the rows the catalogue covers changes nothing the tabular "
        "baseline does not already do, and the stochastic half of association "
        "stage 38 left open is tested here and does not hold."
    )


def _establishes(mt_tab: dict, mt_fc: dict, kept_tab: str, kept_fc: str,
                 n_tasks: int) -> str:
    if kept_tab and kept_fc:
        return (
            "It establishes that **the image input can be made to work for "
            "some tasks once the source instant is the observed launch**: the "
            f"pre-registered rule keeps imagery for {kept_tab} against tabular "
            f"and for {kept_fc} against the point estimate."
        )
    if kept_tab:
        return (
            "It establishes that **the observed launch beats the point "
            "estimate for the tabular comparison but is not what the two-win "
            "threshold is measuring**: the pre-registered rule keeps imagery "
            f"for {kept_tab} against tabular, while with rows, branch and "
            "seeds held fixed the launch instant itself moves "
            f"{mt_fc['n_wins']} of {n_tasks} tasks materially and loses "
            f"{mt_fc['n_losses']}."
        )
    if kept_fc:
        return (
            "It establishes that **where the frame comes from matters, but it "
            "is not what was missing**: with rows, branch and seeds held "
            f"fixed, the observed launch beats the point estimate on "
            f"{mt_fc['n_wins']} of {n_tasks} tasks by a material amount, which "
            f"the pre-registered rule keeps for {kept_fc} - and under that "
            "second heading the label describes the source instant, not "
            f"imagery as such. Against the tabular baseline the same arm wins "
            f"{mt_tab['n_wins']} and loses {mt_tab['n_losses']}, so imagery "
            "with the observed launch is still rejected."
        )
    if mt_fc["n_wins"] > 0:
        return (
            "It establishes that **the stochastic error in tau is real and is "
            f"not what was missing**: the launch instant is material on "
            f"{mt_fc['n_wins']} of {n_tasks} tasks with capacity held fixed, "
            f"with {mt_fc['n_losses']} material losses, but the wins do not "
            "cluster on a parameter, so the two-win threshold is not reached "
            "and the image input remains rejected against the tabular "
            "baseline."
        )
    if mt_tab["n_wins"] > 0:
        return (
            "It establishes that **the stochastic error in tau is not the "
            "binding constraint**: against tabular the launch arm wins "
            f"{mt_tab['n_wins']} of {n_tasks} tasks and loses "
            f"{mt_tab['n_losses']}, while with rows and capacity held fixed it "
            f"moves {mt_fc['n_wins']} tasks by a material amount and loses "
            f"{mt_fc['n_losses']}. The gain therefore comes from imagery being "
            "present at all rather than from where the frame comes from, and "
            "the pre-registered rule still keeps nothing."
        )
    if mt_tab["n_losses"] or mt_fc["n_losses"]:
        return (
            "It establishes that **neither half of association is the binding "
            "constraint**: the systematic bias was removed in stage 38 and the "
            f"stochastic one here, and neither rescued the input - "
            f"{mt_tab['n_losses']} material losses against tabular and "
            f"{mt_fc['n_losses']} against the point estimate. What is left is "
            "the branch's fixed capacity and, after cadence, window, "
            "resolution, centring and launch time have each been tested, the "
            "accumulating evidence that full-disk 193 and 211 A block means "
            "carry no usable signal for these targets at these horizons."
        )
    return (
        "It establishes that **neither half of association is the binding "
        "constraint**: moving every frame by its forecast horizon in stage 38 "
        f"and replacing the point estimate with an observed launch here both "
        f"change nothing material on any of the {n_tasks} tasks, so the image "
        "input stays rejected for a reason that is not where or when the frame "
        "is taken. What is left is the branch's fixed capacity and, after "
        "cadence, window, resolution, centring and launch time have each been "
        "tested, the accumulating evidence that full-disk 193 and 211 A block "
        "means carry no usable signal for these targets at these horizons."
    )


def _write_report(d: dict, md: Path) -> None:
    """Render `reports/AIA_IMAGE_LAUNCH.md` as a pure function of the artefact.

    Every number below is read from `d`, so the report can be regenerated from
    the committed JSON alone (DEC-044) and no wording can claim more than the
    measurement says.
    """
    tasks = list(d["tasks"].values())
    n_tasks = len(tasks)
    n_test = tasks[0]["n_test"]
    n_h = d["association"]["horizons_h"]
    cmp_tab, cmp_fc = d["align_launch_vs_tabular"], d["align_launch_vs_align_fc"]
    mt_tab, mt_fc = cmp_tab["materiality"], cmp_fc["materiality"]
    design, cat, assoc = d["design"], d["catalogue"], d["association"]
    repro = d["reproduction"]
    gaps_tab = sorted(t["align_launch_vs_tabular"]["delta_mae"] for t in tasks)
    gaps_fc = sorted(t["align_launch_vs_align_fc"]["delta_mae"] for t in tasks)
    med_tab = gaps_tab[len(gaps_tab) // 2]
    med_fc = gaps_fc[len(gaps_fc) // 2]

    kept_tab = _names(cmp_tab, "verdict_material", "keep_image_input")
    kept_fc = _names(cmp_fc, "verdict_material", "keep_image_input")
    rej_tab = _names(cmp_tab, "verdict_material", "reject_image_input")
    rej_fc = _names(cmp_fc, "verdict_material", "reject_image_input")
    headline = _headline(mt_tab, mt_fc, kept_tab, kept_fc, rej_tab, rej_fc,
                         n_tasks)
    establishes = _establishes(mt_tab, mt_fc, kept_tab, kept_fc, n_tasks)

    lines = [
        "# AIA launch-time association: an observed CME launch instead of "
        "1 AU/v(t) (DEC-056)",
        "",
        "Stages 34 to 38 rejected AIA imagery as a direct model input at daily "
        "cadence, at 6-hourly cadence, with a three-frame window, at 128x128 "
        "resolution and with the frame centred on the forecast horizon. Stage "
        "38 named three limits it had not touched, and this stage takes the "
        "first: **stochastic association**. `tau` is still a point estimate "
        "built from the speed measured at L1, so a CME that propagates "
        "differently from `1 AU/v(t)` is mis-centred by days at any centring "
        "rule, and only a launch-time source other than `1 AU/v(t)` can address "
        "that.",
        "",
        "The DONKI CME catalogue carries WSA-ENLIL runs that flag an Earth "
        "impact. This stage uses the parent CME's `startTime` as the source "
        "instant whenever such a run can be associated with the row, and the "
        "point estimate everywhere else.",
        "",
        "## Design",
        "",
        "Three arms on one row set:",
        "",
        "* `tabular` - the 64 tabular features, no imagery;",
        "* `align_fc` - `fusion`, one frame at `t + h - 1 AU/v(t)`: stage 38's "
        "arm, reproduced here as an anchor;",
        "* `align_launch` - `fusion`, one frame at the observed CME launch where "
        "an association exists, and at `t + h - 1 AU/v(t)` otherwise.",
        "",
        "The fallback is stage 38's rule on purpose. It means "
        "`align_launch - align_fc` isolates the catalogue alone: the "
        "*stochastic* half of association, not a mixture of that and the "
        "*systematic* shift stage 38 already measured. Both image arms use the "
        "same `fusion` kind, so the parameter count is identical by construction "
        f"({design['align_fc']['total_params']:,} in both, of which "
        f"{design['align_fc']['branch_params']:,} in the branch) and the stage "
        "aborts if that stops being true; the z-score is the transform stage 38 "
        "used, so `align_fc` reproduces stage 38 and both arms are scored "
        "against identical statistics.",
        "",
        f"**Association is causal by construction and asserted at run time.** A "
        f"row may use an ENLIL run only if `modelCompletionTime <= t` - the "
        f"prediction existed when the forecast was made - and `startTime <= t` "
        f"- the eruption had been observed. The stage aborts if any row reads an "
        f"instant later than `t`; the largest instant offset actually observed "
        f"is **{assoc['max_inst_offset_h']:+.1f} h**, and the propagation delay "
        f"itself is at least {assoc['min_tau_h']:.1f} h against a "
        f"{assoc['max_horizon_h']} h horizon. The window is "
        f"{cat['window_h']:.0f} h either side of the target instant `t + h`, "
        "symmetric because the sign of ENLIL's arrival error is not known in "
        "advance, and chosen before the run rather than swept.",
        "",
        f"The catalogue itself checks out: **{cat['audit']['earth_flagged']} "
        f"Earth-flagged runs**, reconciled row by row to the "
        f"{cat['n_arrivals']} distinct runs this stage uses - "
        f"{cat['audit']['arrival_not_after_launch']} arrival precedes its own "
        f"launch and is physically impossible, {cat['audit']['exact_duplicates']} "
        "are exact repeats of one (launch, arrival, completion) triple, and the "
        f"rest carry all three timestamps. They span "
        f"{cat['arrival_first'][:10]} to {cat['arrival_last'][:10]}. The "
        f"transit is p5 {cat['transit_h']['p5']:.1f} h / median "
        f"{cat['transit_h']['median']:.1f} h / p95 "
        f"{cat['transit_h']['p95']:.1f} h - a Sun-to-Earth shock, and a "
        "different quantity from `time21_5`, the 21.5 R_sun coronagraph "
        "crossing, whose median is 7.5 h. The prediction is available before "
        f"the arrival on {cat['prediction_available_before_arrival_pct']:.1f} % "
        f"of runs, with a median lead of "
        f"{cat['prediction_lead_h']['median']:.1f} h, and the run itself "
        f"completes {cat['run_hours_after_launch_median']:.1f} h after launch.",
        "",
        f"Rows are stages 35 to 38's exactly "
        f"({d['rows']['kept']['train']:,} train / {d['rows']['kept']['val']:,} "
        f"val / {d['rows']['kept']['test']:,} test), and neither image index "
        "takes part in the keep rule.",
        "",
        "## What the association actually changes",
        "",
        "| Horizon | Covered rows | Ambiguous | Shift p10 | Shift median | "
        "Shift p90 | Frame differs | Fallbacks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for h in n_h:
        s = assoc["per_horizon"][str(h)]
        lines.append(
            f"| +{h} h | {s['coverage']:,} ({s['coverage_pct']:.1f} %) | "
            f"{s['ambiguous_pct']:.1f} % | {s['shift_p10_h']:+.1f} h | "
            f"{s['shift_median_h']:+.1f} h | {s['shift_p90_h']:+.1f} h | "
            f"{s['frame_differs_pct']:.1f} % | {s['fallbacks']} |"
        )
    lines += [
        "",
        f"Coverage is a **minority of rows** ({assoc['coverage_pct_min']:.1f} to "
        f"{assoc['coverage_pct_max']:.1f} %), which is the honest limit of this "
        "stage: the catalogue only speaks for the rows an ENLIL-flagged CME can "
        "be associated with, and the other rows are identical to `align_fc` by "
        f"construction ({assoc['per_horizon'][str(n_h[0])]['no_association']:,} "
        f"of {d['rows']['kept']['train'] + d['rows']['kept']['val'] + d['rows']['kept']['test']:,} "
        "kept rows at +1 h). Where it does fire the change is real - the median "
        f"shift runs to {assoc['shift_median_h_max_abs']:+.1f} h and the frame "
        f"actually changes on up to {assoc['frame_differs_pct_max']:.1f} % of "
        f"covered rows - but {assoc['ambiguous_pct_max']:.1f} % of covered rows "
        "have more than one arrival inside the window, so the nearest is taken "
        "and that ambiguity is reported here rather than hidden. "
        f"{assoc['fallbacks_total']} of {assoc['index_values']:,} index values "
        f"({assoc['fallback_pct']:.4f} %) found no frame inside the 7-day "
        "tolerance and fell back to the current instant, counted rather than "
        "absorbed.",
        "",
        "## The two comparisons",
        "",
        f"**Launch against tabular** ({mt_tab['floor_pct']} % floor) asks "
        "whether imagery helps at all once the source instant is observed. "
        f"**Launch against the point estimate** ({mt_fc['floor_pct']} % floor) "
        "asks whether the stochastic error in `tau` is what was missing, "
        "holding rows, seeds, branch, head and parameter count fixed.",
        "",
        "**A mechanism reading was declared in advance (DEC-056) and is "
        "reported below as description, not as a verdict:** MAE and R2 "
        "restricted to the covered test rows. The verdict is always the "
        "all-rows one, because a subset verdict would be a different question "
        "asked after seeing the answer.",
        "",
        "## Result",
        "",
        f"**Against the tabular baseline:** {mt_tab['n_wins']} of {n_tasks} "
        f"tasks improve by a material amount and {mt_tab['n_losses']} degrade "
        f"materially, where material means |delta MAE| >= "
        f"{mt_tab['floor_pct']} % of the base arm's MAE. "
        f"{_direction(med_tab, 'the launch arm', 'tabular')}.",
        "",
        f"**Against the point estimate:** {mt_fc['n_wins']} of {n_tasks} tasks "
        f"improve materially and {mt_fc['n_losses']} degrade; "
        f"{_direction(med_fc, 'the launch arm', 'the point estimate')}.",
        "",
        "| Task | MAE tabular | MAE point est. | MAE launch | R2 tabular | "
        "R2 point est. | R2 launch | launch - tabular | launch - point est. | "
        "Favours vs tabular | Favours vs point est. |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in sorted(tasks, key=lambda v: (v["param"], v["horizon_h"])):
        name = f"{_esc(LABEL.get(t['param'], t['param']))} +{t['horizon_h']} h"
        lines.append(
            f"| {name} | {t['mae_tabular']:.4f} | {t['mae_align_fc']:.4f} "
            f"| {t['mae_align_launch']:.4f} | {t['r2_tabular']:.4f} "
            f"| {t['r2_align_fc']:.4f} | {t['r2_align_launch']:.4f} "
            f"| {t['align_launch_vs_tabular']['delta_mae']:+.4f} "
            f"| {t['align_launch_vs_align_fc']['delta_mae']:+.4f} "
            f"| {t['align_launch_vs_tabular']['favours']} "
            f"| {t['align_launch_vs_align_fc']['favours']} |")

    lines += [
        "",
        "### Covered rows only (descriptive, not a verdict)",
        "",
        "The rows the catalogue can actually speak for. The all-rows numbers "
        "above dilute any effect on these rows by the coverage fraction, so "
        "this table is where a real catalogue effect would be visible; it does "
        "not decide the verdict.",
        "",
        "| Task | Covered test rows | MAE point est. | MAE launch | delta | "
        "R2 point est. | R2 launch |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in sorted(tasks, key=lambda v: (v["param"], v["horizon_h"])):
        s = t["covered_subset"]
        name = f"{_esc(LABEL.get(t['param'], t['param']))} +{t['horizon_h']} h"
        if s["n_test_covered"] == 0 or s["mae_align_launch"] is None:
            lines.append(f"| {name} | 0 | - | - | - | - | - |")
            continue
        lines.append(
            f"| {name} | {s['n_test_covered']:,} | {s['mae_align_fc']:.4f} "
            f"| {s['mae_align_launch']:.4f} | {s['delta_mae']:+.4f} "
            f"| {s['r2_align_fc']:.4f} | {s['r2_align_launch']:.4f} |")

    lines += [
        "",
        "## Verdict",
        "",
        "The verdict names below are the pre-registered stage-18 labels, kept "
        "verbatim from stages 34 to 38 so the stages stay comparable. Under the "
        "second heading they refer to the **source instant**, not to imagery as "
        "such: `keep_image_input` there means the observed launch is materially "
        "better than the point estimate.",
        "",
        "**Imagery with the observed launch, against the tabular baseline** "
        "(material reading, the one to quote):",
        "",
    ]
    for p, v in sorted(_verdicts(cmp_tab).items()):
        lines.append(f"* **{LABEL.get(p, p)}** - `{v['verdict_material']}` "
                     f"({v['material_wins']} material win(s), "
                     f"{v['material_losses']} material loss(es) of {len(n_h)} "
                     "horizons)")
    lines += [
        "",
        _summary(mt_tab, n_tasks),
        "",
        "**The source instant, with rows and capacity held fixed** (launch "
        "minus point estimate):",
        "",
    ]
    for p, v in sorted(_verdicts(cmp_fc).items()):
        lines.append(f"* **{LABEL.get(p, p)}** - `{v['verdict_material']}` "
                     f"({v['material_wins']} material win(s), "
                     f"{v['material_losses']} material loss(es) of {len(n_h)} "
                     "horizons)")
    lines += [
        "",
        _summary(mt_fc, n_tasks),
        "",
        headline,
        "",
        "## What this does and does not establish",
        "",
        establishes,
        "",
        "It does **not** establish that imagery cannot help in principle, and "
        "it does not close the content question: this stage changes *which* "
        "frame is read, not *what* the frame contains. Two limits remain "
        "untouched:",
        "",
        "1. **Coverage.** The catalogue speaks for a minority of rows. A null "
        "result here is a statement about the rows ENLIL can be associated "
        "with, and about the fallback rows only insofar as they are identical "
        "to `align_fc`.",
        "2. **Content.** After cadence, window, resolution, centring and "
        "launch time have each been tested, the remaining candidate reason is "
        "the input itself: full-disk 193 and 211 A block means may not carry "
        "usable signal for L1 solar wind at 1-24 h. That is a claim about the "
        "features and is still an inference, not a measurement.",
        "",
        "## Reproduction",
        "",
    ]
    if repro.get("available"):
        for a in repro["arms"]:
            lines.append(
                f"* `{a['arm']}` lands within {a['max_abs_delta_mae']:.2e} of MAE "
                f"of stage 38's `{a['arm']}` arm over {a['n_matched']} matched "
                f"fits."
            )
        lines += [
            "",
            "The anchor was also checked before any fit was spent: `align_fc`'s "
            "index agrees with stage 38's `corrected_image_index` on every row "
            f"of every horizon ({repro.get('index_max_rows_differing', 0)} rows "
            "differ). So this build reproduces the previous one where the arms "
            "overlap, and `align_launch - align_fc` is a catalogue comparison "
            "rather than a re-run of an arm that had quietly drifted.",
        ]
    else:
        lines += [
            "",
            "The stage-38 anchors were not available to compare against, so the "
            "arms of this stage are not cross-checked against the previous "
            "build.",
        ]
    lines += [
        "",
        "Kernels run deterministically (`cudnn.deterministic`, "
        "`use_deterministic_algorithms(True, warn_only=True)`), as in stages 34 "
        "to 38. Both image caches are rebuilt from the raw FITS files when "
        "absent and are not committed; they are derived data, not evidence.",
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
