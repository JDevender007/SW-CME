"""Stage 40 - AIA content probe: a shuffle control on the row-to-frame pairing
(DEC-058).

Stages 34 to 39 each removed one candidate explanation for the image input's
failure - cadence, temporal context, resolution, the systematic `h`-hour
centring bias, the stochastic error in the propagation delay - and every one of
them kept the row-to-frame pairing correct. Stage 39's report therefore closes
with an *inference*: that full-disk 193 and 211 A block means may carry no
usable signal for L1 solar wind at 1-24 h. It says so itself, and flags it as a
claim about the features rather than about the architecture.

This stage measures it. Three arms on one row set:

  * ``tabular``  - the 64 tabular features, no imagery;
  * ``align_fc`` - ``fusion``, frame at ``t + h - 1 AU/v(t)``: stage 39's arm,
                   and therefore the reproduction anchor;
  * ``shuffle``  - ``fusion``, **the same frames** ``align_fc`` reads, with the
                   row-to-frame pairing permuted within each split.

Only the pairing moves. Rows, features, frames, standardisation, branch, head,
parameter count, seeds, epoch budget and early stopping are identical, and both
image arms share one model kind, so the parameter count is the same by
construction and the stage aborts if that stops being true. The permutation is
drawn once per split from a seed fixed before the run, is the same for both
model seeds, preserves each split's frame multiset exactly, and is applied to
every horizon from one position permutation so no horizon gets a luckier draw.

Two comparisons:

  * ``align_fc - shuffle`` - the content probe, and the decisive one;
  * ``align_fc - tabular`` - the standing image-against-baseline comparison,
    measured in this run so that all three arms appear under the same
    pre-registered labels. ``shuffle - tabular`` is not classified separately:
    it is exactly the difference of the two, and a third classification would
    be a third chance to find something.

Artefacts
---------
  results/exp_27_aia_content/aia_content.csv
  results/exp_27_aia_content/aia_content.json
  reports/AIA_IMAGE_CONTENT.md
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
ARMS = ("tabular", "align_fc", "shuffle")
# Both image arms use the same model kind on purpose: identical parameter counts
# by construction, so the comparison cannot be explained by capacity.
ARMS_BY_KIND = {"tabular": "tabular", "align_fc": "fusion", "shuffle": "fusion"}
MAX_EPOCHS = 30
PATIENCE = 5
BATCH = 512
LR = 1e-3
DRAWS = 2000
# unchanged from stages 34 to 39, and for the same reason (DEC-048): a paired
# bootstrap on >50k rows resolves effects far below anything that matters.
FLOOR_PCT = 0.5
# Fixed before the run and not swept (DEC-058). One seed, one position
# permutation per split, drawn once and reused for every horizon and both model
# seeds - a search over permutations would be a search over answers.
SHUFFLE_SEED = 40
# A permutation of this size leaves ~1 row per split on its own frame by
# chance; anything below this means the pairing was not actually destroyed.
MIN_CHANGED_PCT = 99.0

LABEL = {
    "flow_speed_kms": "Vsw",
    "proton_density_cm3": "Np",
    "b_field_mag_avg_nt": "|B|",
    "bz_gsm_nt": "Bz",
}


# ------------------------------------------------------------------ indexes
def instant_image_index(instants: np.ndarray, img_dates: np.ndarray,
                        tolerance_days: float = A.TOLERANCE_DAYS) -> np.ndarray:
    """Latest frame at or before each instant, else -1.

    Byte-for-byte the same `merge_asof(direction="backward")` path as
    `aia_image.causal_image_index`; only the instant differs, so the arm that
    uses it differs from stage 39's `align_fc` only if the instant does.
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


def fc_instant(t_ns: np.ndarray, speed: np.ndarray, horizon_h: float
               ) -> np.ndarray:
    """`t + h - 1 AU/v(t)`, the expression stages 38 and 39 used.

    Copied rather than re-derived: the two round-trip through a different unit
    (`days`, not hours) and a 1 ns difference in the instant could flip an
    anchor row.
    """
    t = pd.to_datetime(t_ns)
    v = np.maximum(np.nan_to_num(np.asarray(speed, dtype=float), nan=400.0), 50.0)
    tau = pd.to_timedelta(A.AU_KM / v / 86400.0, unit="D")
    return (t - tau + pd.to_timedelta(horizon_h, unit="h")).to_numpy(
        "datetime64[ns]")


def fc_image_index(t_ns: np.ndarray, speed: np.ndarray, img_dates: np.ndarray,
                   horizon_h: float) -> np.ndarray:
    """The `align_fc` row-to-frame index for one horizon, before fallback."""
    return instant_image_index(fc_instant(t_ns, speed, horizon_h), img_dates)


# ------------------------------------------------------------------- shuffle
def position_permutation(kept: dict[str, np.ndarray], seed: int = SHUFFLE_SEED
                         ) -> dict[str, np.ndarray]:
    """One permutation of row *positions* per split, drawn once.

    Drawn once and reused for every horizon and both model seeds, so the
    destroyed pairing is the same everywhere: no horizon and no seed gets a
    luckier draw, and the control is a single measurement rather than an
    average over permutations.
    """
    rng = np.random.default_rng(seed)
    return {name: rng.permutation(len(kept[name]))
            for name in ("train", "val", "test")}


def apply_permutation(idx: np.ndarray, kept: dict[str, np.ndarray],
                      orders: dict[str, np.ndarray]) -> tuple[np.ndarray, dict]:
    """Re-pair the kept rows of each split, and prove what the move did.

    The frame multiset of a split is asserted identical before and after, so
    both image arms are scored against the same frames in the same split: the
    only thing that changes is which row reads which of them.
    """
    out = idx.copy()
    stats: dict[str, dict] = {}
    for name in ("train", "val", "test"):
        rows = np.asarray(kept[name])
        before = out[rows]
        after = before[orders[name]]
        if not np.array_equal(np.sort(before), np.sort(after)):
            raise SystemExit(
                f"[40] the {name} permutation changed the frame multiset: the "
                "shuffle arm would not be scored on the same frames")
        out[rows] = after
        fixed = int((after == before).sum())
        n = int(len(rows))
        stats[name] = {
            "rows": n,
            "fixed_points": fixed,
            "fixed_pct": 100.0 * fixed / max(n, 1),
            "changed_pct": 100.0 * (n - fixed) / max(n, 1),
            "unique_frames": int(len(np.unique(before))),
            "unique_frames_after": int(len(np.unique(after))),
            "multiset_preserved": True,
        }
    return out, stats


# ---------------------------------------------------------------------- model
def _standardise_inplace(images: np.ndarray, used: np.ndarray) -> np.ndarray:
    """Per-channel z-score from the frames `align_fc`'s training rows use.

    Deliberately the transform stages 38 and 39 used - the *current*
    alignment's own training frame set - so that `align_fc` reproduces stage
    39 bit for bit, and so both image arms of this stage are scored against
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
    """b - a on the mean-of-seeds absolute error, in the stage-34..39 shape."""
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
    which row reads which frame, so the capacity half of that claim is measured
    from the instantiated model rather than asserted in prose.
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
        raise SystemExit(f"[40] cannot load the stage-38 anchor from {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    P = paths()
    ddir = P["processed"] / "v2"
    daily = P["processed"] / "aia_images_64.npz"
    six64 = P["processed"] / "aia_images_6h_64.npz"
    out = P["results"] / "exp_27_aia_content"
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 40 - AIA content probe: a shuffle control on the row-to-frame "
          "pairing (DEC-058)", flush=True)
    print("=" * 70, flush=True)

    for cache, roots, name, px in (
        (daily, {193: Path(P["aia_193"]), 211: Path(P["aia_211"])}, "daily", 64),
        (six64, {193: Path(P["aia_193_6h"]), 211: Path(P["aia_211_6h"])},
         "6-hourly 64 px", 64),
    ):
        if not cache.exists():
            print(f"[40] {name} cache missing; building it from "
                  f"{list(roots.values())}", flush=True)
            made = A.build_cache(roots, cache, pixels=px)
            print(f"[40] built {made['n_frames']} frames, cadence "
                  f"{made['cadence_hours']} h, {made['first']} -> {made['last']}, "
                  f"{made['shape']}, {made['bytes'] / 1e6:.1f} MB", flush=True)

    man = json.loads((ddir / "manifest_core.json").read_text(encoding="utf-8"))
    cols = list(man["feature_cols"])

    d_dates, _ = A.load_cache(daily)
    s_dates, s_images = A.load_cache(six64)
    print(f"[40] daily cache    : {len(d_dates)} frames {d_dates[0]} -> {d_dates[-1]}",
          flush=True)
    print(f"[40] 6-hourly cache : {len(s_dates)} frames {s_dates[0]} -> {s_dates[-1]} "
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
        print(f"[40] {name}: {len(df):,} rows, daily {float((v['idx_d'] >= 0).mean()):.4f}, "
              f"current {float((v['idx_now'] >= 0).mean()):.4f}", flush=True)

    # The row set of stages 35, 36, 37, 38 and 39 exactly. Neither image index
    # takes part in this rule, so the population is fixed before any arm is
    # fitted and the anchors can be checked.
    keep = {k: np.flatnonzero((v["idx_d"] >= 0) & (v["idx_now"] >= 0))
            for k, v in splits.items()}
    n_kept = {k: int(len(v)) for k, v in keep.items()}
    n_dropped = {k: int(len(splits[k]["df"]) - len(keep[k])) for k in splits}
    print(f"[40] rows kept: {n_kept} (dropped {n_dropped})", flush=True)

    offsets, start = {}, 0
    for k in ("train", "val", "test"):
        offsets[k] = start
        start += len(splits[k]["df"])
    # absolute positions, which is what the permutation permutes
    kept_abs = {"train": keep["train"] + offsets["train"],
                "val": keep["val"] + offsets["val"],
                "test": keep["test"] + offsets["test"]}
    tr, va, te = kept_abs["train"], kept_abs["val"], kept_abs["test"]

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
    print(f"[40] min tau {min_tau_h:.1f} h > max horizon {max_h} h -> "
          f"causal={causal_tau}", flush=True)
    if not causal_tau:
        raise SystemExit(
            f"[40] tau ({min_tau_h:.1f} h) does not exceed the {max_h} h horizon "
            "on every row, so t + h - tau would read a future frame")

    # ---- the index, one pass per horizon ---------------------------------
    idx_fc: dict[int, np.ndarray] = {}
    idx_shuf: dict[int, np.ndarray] = {}
    shuffle_stats: dict[str, dict] = {}
    max_inst_offset_h = -np.inf
    anchor_max_delta = 0
    anchor_checked = False
    fallbacks_by_h: dict[int, int] = {}
    # one position permutation for every horizon and both seeds (DEC-058)
    orders = position_permutation(kept_abs, SHUFFLE_SEED)
    m38 = _stage38_module()

    for h in C.HORIZONS:
        inst = fc_instant(t_all, speed_all, float(h))
        # the instant actually read must never be later than the forecast time
        offset_h = (inst.astype("int64") - t_all.astype("int64")) / 3.6e12
        max_inst_offset_h = max(max_inst_offset_h, float(offset_h.max()))
        if offset_h.max() > 0.0:
            raise SystemExit(
                f"[40] h={h}: {int((offset_h > 0).sum())} rows read an instant "
                "after t - the alignment reads the future")

        raw = instant_image_index(inst, s_dates)

        # A stage-38 cross-check on the anchor index, before any fit is spent:
        # `align_fc` must be stage 38's `align_fc`, element for element.
        ref = np.concatenate([
            m38.corrected_image_index(splits[k]["df"]["timestamp_utc"],
                                      splits[k]["speed"], s_dates, float(h))
            for k in ("train", "val", "test")])
        delta = int((ref != raw).sum())
        anchor_max_delta = max(anchor_max_delta, delta)
        anchor_checked = True
        if delta:
            raise SystemExit(f"[40] h={h}: {delta} rows differ from stage 38's "
                             "corrected index, so align_fc is not an anchor")

        # an instant with no frame inside the 7-day tolerance falls back to the
        # current instant, exactly as stages 38 and 39 did; counted, not absorbed
        idx_f = raw.copy()
        bad = (idx_f < 0) & kept_any
        idx_f[bad] = idx_now[bad]
        fallbacks_by_h[int(h)] = int(bad.sum())

        idx_s, st = apply_permutation(idx_f, kept_abs, orders)
        # the shuffle arm must never read a frame the true arm does not read
        for name in ("train", "val", "test"):
            if not np.array_equal(np.sort(idx_s[kept_abs[name]]),
                                  np.sort(idx_f[kept_abs[name]])):
                raise SystemExit(f"[40] h={h}: the {name} split's frames differ "
                                 "between align_fc and shuffle")

        idx_fc[h] = idx_f
        idx_shuf[h] = idx_s
        shuffle_stats[str(h)] = {
            "per_split": st,
            "rows": int(sum(v["rows"] for v in st.values())),
            "fixed_points": int(sum(v["fixed_points"] for v in st.values())),
            "changed_pct": float(np.average(
                [v["changed_pct"] for v in st.values()],
                weights=[v["rows"] for v in st.values()])),
            "unique_frames_true": int(len(np.unique(idx_f[kept_any]))),
            "unique_frames_shuffled": int(len(np.unique(idx_s[kept_any]))),
            "multiset_preserved": all(v["multiset_preserved"] for v in st.values()),
        }
        s = shuffle_stats[str(h)]
        if not s["multiset_preserved"] or s["changed_pct"] <= MIN_CHANGED_PCT:
            raise SystemExit(f"[40] h={h}: the shuffle did not destroy the "
                             f"pairing (changed {s['changed_pct']:.4f} %)")
        print(f"[40] h={h:>2} h: shuffle changed {s['changed_pct']:.4f} % of "
              f"{s['rows']:,} kept rows ({s['fixed_points']} kept their own "
              f"frame), frames {s['unique_frames_true']} -> "
              f"{s['unique_frames_shuffled']}, multiset preserved", flush=True)

    total_fallbacks = int(sum(fallbacks_by_h.values()))
    n_index_values = int(kept_any.sum() * len(C.HORIZONS))
    print(f"[40] align_fc fallbacks {total_fallbacks} of {n_index_values:,} "
          f"index values ({100.0 * total_fallbacks / n_index_values:.4f} %); "
          f"max instant offset vs t {max_inst_offset_h:+.1f} h", flush=True)
    if not anchor_checked:
        raise SystemExit("[40] the stage-38 anchor index was never compared")

    _standardise_inplace(s_images, np.unique(idx_now[tr]))
    print(f"[40] tabular {x_tab.shape}, images {s_images.shape}", flush=True)

    # Each shape is built from its own arm's declared kind, so this comparison
    # is not the template's tautology (`_model_shape("fusion")` against itself):
    # it fires if `ARMS_BY_KIND` ever puts different kinds under the two image
    # arms, which is exactly the condition that would turn this into a capacity
    # comparison rather than a pairing one.
    m_fc = _model_shape(ARMS_BY_KIND["align_fc"])
    m_shu = _model_shape(ARMS_BY_KIND["shuffle"])
    if m_fc["total_params"] != m_shu["total_params"]:
        raise SystemExit(
            f"[40] parameter counts differ ({m_fc['total_params']} vs "
            f"{m_shu['total_params']}): the content probe would be a capacity "
            "comparison, which DEC-058 forbids")
    if ARMS_BY_KIND["align_fc"] != ARMS_BY_KIND["shuffle"]:
        raise SystemExit("[40] the two image arms must share a model kind")
    print(f"[40] params: both image arms {m_fc['total_params']} "
          f"(branch {m_fc['branch_params']}, stride {m_fc['first_stride']})",
          flush=True)

    # ---- the row set must not have moved relative to stages 35-39 ----------
    for prev_rel in ("exp_26_aia_launch/aia_launch.json",
                     "exp_25_aia_association/aia_association.json"):
        prev = P["results"] / prev_rel
        if prev.exists():
            expect = json.loads(prev.read_text(encoding="utf-8"))["rows"]["kept"]
            if expect != n_kept:
                raise SystemExit(f"[40] row set {n_kept} != {prev_rel} {expect}")
            print(f"[40] row set matches {prev_rel}: {n_kept}", flush=True)
            break

    rows: list[dict] = []
    for_vs_tab: dict[str, dict] = {}
    for_vs_shuf: dict[str, dict] = {}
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

            idx_f, idx_s = idx_fc[h], idx_shuf[h]
            res: dict[str, list[dict]] = {a: [] for a in ARMS}
            for seed in SEEDS:
                for arm in ARMS:
                    idx = idx_s if arm == "shuffle" else (
                        idx_f if arm == "align_fc" else idx_now)
                    r = _fit_arm(arm, x_tab, y_res, cur, idx, tr, va, te,
                                 s_images, seed)
                    res[arm].append(r)
                    rows.append({"task": task, "param": param, "horizon_h": h,
                                 **{k: v for k, v in r.items()
                                    if k not in ("err", "pred", "y_true")}})
                    print(f"[40] {task:<24} {arm:<13} seed {seed} "
                          f"MAE {r['test_MAE']:.4f} R2 {r['test_R2']:+.4f} "
                          f"({r['epochs']} ep, {r['train_seconds']:.0f}s)", flush=True)

            # the content probe: `align_fc` is the better arm, so a negative
            # delta means the correctly-paired frame won
            c_shuf = _comparison(res, "shuffle", "align_fc", param, h)
            c_tab = _comparison(res, "tabular", "align_fc", param, h)
            for_vs_shuf[task] = dict(c_shuf)
            for_vs_tab[task] = dict(c_tab)

            per_task[task] = {
                "param": param, "horizon_h": h, "n_test": int(len(te)),
                "mae_tabular": float(np.mean([r["test_MAE"] for r in res["tabular"]])),
                "mae_align_fc": float(np.mean([r["test_MAE"] for r in res["align_fc"]])),
                "mae_shuffle": float(np.mean([r["test_MAE"] for r in res["shuffle"]])),
                "r2_tabular": float(np.mean([r["test_R2"] for r in res["tabular"]])),
                "r2_align_fc": float(np.mean([r["test_R2"] for r in res["align_fc"]])),
                "r2_shuffle": float(np.mean([r["test_R2"] for r in res["shuffle"]])),
                "align_fc_vs_shuffle": {k: c_shuf[k] for k in
                                        ("delta_mae", "ci95", "significant",
                                         "favours")},
                "align_fc_vs_tabular": {k: c_tab[k] for k in
                                        ("delta_mae", "ci95", "significant",
                                         "favours")},
                "epochs": {a: float(np.mean([r["epochs"] for r in res[a]]))
                           for a in ARMS},
            }
            pt = per_task[task]
            print(f"[40] {task:<24} tab {pt['mae_tabular']:.4f} | fc "
                  f"{pt['mae_align_fc']:.4f} | shu {pt['mae_shuffle']:.4f} || "
                  f"fc-tab {c_tab['delta_mae']:+.4f} ({c_tab['favours']}) | "
                  f"fc-shu {c_shuf['delta_mae']:+.4f} ({c_shuf['favours']})",
                  flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(out / "aia_content.csv", index=False)

    # Stage 39's `tabular` and `align_fc` arms are this stage's anchors: same
    # rows, same frames, same standardisation, same code path. Measuring the
    # agreement is what makes `align_fc - shuffle` a pairing comparison rather
    # than a re-run of arms that had quietly drifted.
    repro: dict = {"available": False, "arms": [], "n_matched": 0,
                   "max_abs_delta_mae": None}
    prev = P["results"] / "exp_26_aia_launch" / "aia_launch.csv"
    if prev.exists():
        old = pd.read_csv(prev)
        for arm in ("tabular", "align_fc"):
            o = old[old["arm"] == arm][["task", "seed", "test_MAE"]]
            n = table[table["arm"] == arm][["task", "seed", "test_MAE"]]
            merged = n.merge(o, on=["task", "seed"], suffixes=("_now", "_stage39"))
            delta = (merged["test_MAE_now"] - merged["test_MAE_stage39"]).abs()
            entry = {"arm": arm, "vs": f"stage-39 {arm}",
                     "n_matched": int(len(merged)),
                     "max_abs_delta_mae": float(delta.max()) if len(delta) else None,
                     "median_abs_delta_mae": float(delta.median()) if len(delta) else None}
            repro["arms"].append(entry)
            if len(merged):
                print(f"[40] {arm} arm vs stage-39 {arm}: {len(merged)} matched "
                      f"fits, max |dMAE| {entry['max_abs_delta_mae']:.2e}", flush=True)
        repro["n_matched"] = int(sum(a["n_matched"] for a in repro["arms"]))
        mx = [a["max_abs_delta_mae"] for a in repro["arms"]
              if a["max_abs_delta_mae"] is not None]
        repro["max_abs_delta_mae"] = float(max(mx)) if mx else None
        repro["source"] = str(prev.relative_to(ROOT))
        repro["index_max_rows_differing"] = int(anchor_max_delta)
        repro["available"] = bool(repro["arms"]) and all(
            a["n_matched"] == 40 for a in repro["arms"])

    cmp_shuf = A.classify(for_vs_shuf, FLOOR_PCT, better="align_fc",
                          base="shuffle")
    cmp_tab = A.classify(for_vs_tab, FLOOR_PCT, better="align_fc",
                         base="tabular")
    mt_c, mt_t = cmp_shuf["materiality"], cmp_tab["materiality"]
    print(f"[40] align_fc vs shuffle: {mt_c['n_wins']} material win(s), "
          f"{mt_c['n_losses']} material loss(es)", flush=True)
    print(f"[40] align_fc vs tabular: {mt_t['n_wins']} material win(s), "
          f"{mt_t['n_losses']} material loss(es)", flush=True)
    for tag, blk in (("shuffle", cmp_shuf), ("tabular", cmp_tab)):
        print(f"[40] vs {tag} verdicts: " + ", ".join(
            f"{LABEL.get(p, p)} {v['verdict_material']} "
            f"({v['material_wins']}w/{v['material_losses']}l)"
            for p, v in _verdicts(blk).items()), flush=True)
    for task, pt in per_task.items():
        pt["pct_vs_shuffle"] = for_vs_shuf[task]["pct_delta"]
        pt["material_vs_shuffle"] = for_vs_shuf[task]["material"]
        pt["pct_vs_tabular"] = for_vs_tab[task]["pct_delta"]
        pt["material_vs_tabular"] = for_vs_tab[task]["material"]

    fixed_total = int(sum(v["fixed_points"] for v in shuffle_stats.values()))
    changed_min = min(v["changed_pct"] for v in shuffle_stats.values())
    multiset_ok = all(v["multiset_preserved"] for v in shuffle_stats.values())

    doc = {
        "stage": 40,
        "decision": "DEC-058",
        "design": {
            "question": ("stages 34 to 39 changed cadence, window, resolution, "
                         "centring and source instant while always keeping the "
                         "row-to-frame pairing correct; does the content of the "
                         "frame carry usable signal for L1 solar wind at 1-24 h?"),
            "arms": {
                "tabular": "64 features, no imagery",
                "align_fc": ("fusion, frame at t + h - 1 AU/v(t); stage 39's "
                             "arm, reproduced here as an anchor"),
                "shuffle": ("fusion, the same frames align_fc reads, with the "
                            "row-to-frame pairing permuted within each split"),
            },
            "row_rule": ("a row is kept if a daily frame and a current-alignment "
                         "frame both exist, which is exactly the row set of "
                         "stages 35 to 39; neither image index takes part in "
                         "the rule"),
            "target": ("all arms predict the residual y - current value and add "
                       "it back before scoring, as stages 14 and 34-39 do"),
            "seeds": list(SEEDS), "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
            "batch": BATCH, "lr": LR,
            "floor_pct": FLOOR_PCT,
            "align_fc": m_fc, "shuffle_model": m_shu,
            "arms_list": list(ARMS),
            "alignment_fc": ("latest frame at or before t + h - 1 AU / v(t), "
                             "7-day tolerance"),
            "shuffle": {
                "seed": SHUFFLE_SEED,
                "scope": ("within split, over the kept rows of that split only, "
                          "so no frame crosses a split boundary"),
                "drawn_once": True,
                "same_for_both_model_seeds": True,
                "one_position_permutation_for_all_horizons": True,
                "multiset_preserved": multiset_ok,
                "fixed_points_total": fixed_total,
                "changed_pct_min": changed_min,
                "min_changed_pct_threshold": MIN_CHANGED_PCT,
            },
            "standardisation": ("z-score from align_fc's own training frames - "
                                "the transform stages 38 and 39 used - so "
                                "align_fc reproduces stage 39 and both image "
                                "arms share it"),
            "comparisons": {
                "align_fc_vs_shuffle": ("does the correctly-paired frame beat a "
                                        "shuffled one? the content probe, and "
                                        "the decisive one"),
                "align_fc_vs_tabular": ("the standing image-against-baseline "
                                        "comparison, measured in this run so all "
                                        "three arms appear under the same "
                                        "pre-registered labels; shuffle minus "
                                        "tabular is exactly the difference of "
                                        "the two and is not classified again"),
            },
            "significance": f"paired moving-block bootstrap, 24 h blocks, {DRAWS} draws",
        },
        "shuffle": {
            "seed": SHUFFLE_SEED,
            "per_horizon": shuffle_stats,
            "fixed_points_total": fixed_total,
            "changed_pct_min": changed_min,
            "multiset_preserved_all": multiset_ok,
            "rows_permuted": int(sum(kept_abs[k].size for k in kept_abs)),
        },
        "alignment": {
            "horizons_h": [int(h) for h in C.HORIZONS],
            "causal_all_horizons": bool(max_inst_offset_h <= 0.0),
            "max_inst_offset_h": float(max_inst_offset_h),
            "min_tau_h": min_tau_h,
            "max_horizon_h": max_h,
            "fallbacks_total": total_fallbacks,
            "index_values": n_index_values,
            "fallback_pct": 100.0 * total_fallbacks / n_index_values,
            "per_horizon_fallbacks": {str(k): v for k, v in fallbacks_by_h.items()},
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
        "align_fc_vs_shuffle": cmp_shuf,
        "align_fc_vs_tabular": cmp_tab,
        "compute": {
            "device": table["device"].iloc[0],
            "fits": int(len(table)),
            "total_train_seconds": float(table["train_seconds"].sum()),
            "median_epochs": {a: float(table[table["arm"] == a]["epochs"].median())
                              for a in ARMS},
        },
    }
    A.write_json(out / "aia_content.json", doc)
    _write_report(doc, P["reports"] / "AIA_IMAGE_CONTENT.md")
    print(f"[40] wrote {out / 'aia_content.json'}", flush=True)
    print(f"[40] wrote {P['reports'] / 'AIA_IMAGE_CONTENT.md'}", flush=True)
    print("STAGE 40 OK", flush=True)
    return 0


def _ns(s) -> np.ndarray:
    """UTC nanosecond timestamps as a positional naive `datetime64[ns]` array.

    Every timestamp in this stage means the same UTC instant, so dropping the
    tz after converting to UTC leaves the comparisons well defined and keeps
    them positional - a pandas index can never mis-align two arrays here.
    """
    x = pd.to_datetime(pd.Series(np.asarray(s)))
    if x.dt.tz is None:
        x = x.dt.tz_localize("UTC")
    x = x.dt.tz_convert("UTC").dt.tz_localize(None)
    return x.to_numpy("datetime64[ns]")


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


def _headline(mt_c: dict, mt_t: dict, kept_c: str, rej_c: str, mixed_c: str,
              kept_t: str, rej_t: str, n_tasks: int) -> str:
    """The verdict sentence, chosen from the measured counts and nothing else."""
    if (kept_c and rej_c) or mixed_c:
        return (
            "So the content probe splits rather than answering: with rows, "
            "frames, branch and seeds held fixed, destroying only the pairing "
            f"moves {mt_c['n_wins']} of {n_tasks} tasks by a material amount in "
            f"one direction and {mt_c['n_losses']} in the other"
            + (f", with {mixed_c} reaching both thresholds on the same "
               "parameter" if mixed_c else "")
            + ". Content is therefore not uniformly useless, and it is not "
            "uniformly useful either - the pre-registered rule keeps "
            f"{kept_c or 'nothing'} and rejects {rej_c or 'nothing'}."
        )
    if kept_c:
        return (
            "So the frame's content does carry usable signal: with rows, "
            "frames, branch and seeds held fixed, the correctly-paired frame "
            f"beats the shuffled one on {mt_c['n_wins']} of {n_tasks} tasks by "
            f"a material amount and loses {mt_c['n_losses']}, which keeps "
            f"{kept_c} for the image input. Stage 39's last inference is "
            "therefore refuted by measurement: the limit is what the encoder "
            "does with the frames, not whether the frames carry anything."
            + (f" Against the tabular baseline the same arm wins {mt_t['n_wins']} "
               f"and loses {mt_t['n_losses']}, so "
               + (f"it also clears the baseline for {kept_t}."
                  if kept_t else
                  "it still does not clear the baseline."))
        )
    if rej_c:
        return (
            "So destroying the pairing helps, which is the opposite of usable "
            "signal: with rows, frames, branch and seeds held fixed the "
            f"correctly-paired frame is materially worse than a shuffled one on "
            f"{mt_c['n_losses']} of {n_tasks} tasks and better on "
            f"{mt_c['n_wins']}, and the pre-registered rule rejects "
            f"{rej_c}. Whatever the branch reads out of these frames, reading "
            "it at the right row is not what turns it into skill, so stage "
            "39's last inference stands as a measurement."
            + (f" Against the tabular baseline the same arm wins "
               f"{mt_t['n_wins']} and loses {mt_t['n_losses']}"
               + (f", rejected for {rej_t}." if rej_t else "."))
        )
    if mt_c["n_wins"] or mt_c["n_losses"]:
        return (
            "So the content probe moves some tasks but no parameter reaches the "
            f"two-win threshold: with rows, frames, branch and seeds held fixed "
            f"it changes {mt_c['n_wins']} of {n_tasks} tasks materially in one "
            f"direction and {mt_c['n_losses']} in the other, so the pre-registered "
            "rule keeps nothing for content. Against the tabular baseline the "
            f"same arm wins {mt_t['n_wins']} and loses {mt_t['n_losses']}."
        )
    return (
        "So the content probe is flat: with rows, frames, branch and seeds held "
        f"fixed, destroying only the pairing changes nothing by a material "
        f"amount on any of the {n_tasks} tasks, while against the tabular "
        f"baseline the correctly-paired arm wins {mt_t['n_wins']} and loses "
        f"{mt_t['n_losses']}. The frame content carries no usable signal for "
        "these targets at these horizons, which turns stage 39's last "
        "inference into a measurement."
    )


def _establishes(mt_c: dict, mt_t: dict, kept_c: str, rej_c: str, mixed_c: str,
                 kept_t: str, n_tasks: int) -> str:
    if (kept_c and rej_c) or mixed_c:
        return (
            "It establishes that **the pairing matters for some parameters and "
            "not others**: the pre-registered rule keeps "
            f"{kept_c or 'nothing'} and rejects {rej_c or 'nothing'}"
            + (f", with {mixed_c} winning and losing on the same parameter"
               if mixed_c else "")
            + ". The content question is therefore answered per parameter "
            "rather than in one direction, and no single sentence about "
            f"\"the input\" is supported by these {n_tasks} tasks."
        )
    if kept_c:
        return (
            "It establishes that **the content of the frame carries usable "
            "signal and the binding limit is the encoder**: with rows, frames, "
            f"branch and seeds held fixed, the correctly-paired arm beats the "
            f"shuffled one on {mt_c['n_wins']} of {n_tasks} tasks materially, "
            f"which the pre-registered rule keeps for {kept_c}. Stages 34 to 39 "
            "tested where and when the frame comes from; this one shows the "
            "frame itself is worth something."
            + ("" if kept_t else
               " Against the tabular baseline the same arm still wins "
               f"{mt_t['n_wins']} and loses {mt_t['n_losses']}, so usable "
               "content has not yet become skill against no imagery at all.")
        )
    if rej_c:
        return (
            "It establishes that **the pairing is not where the signal is**: "
            "with rows, frames, branch and seeds held fixed, giving the branch "
            f"a frame from the wrong row is materially better on "
            f"{mt_c['n_losses']} of {n_tasks} tasks and worse on "
            f"{mt_c['n_wins']}, so the correct pairing is not what the model "
            "is using. Combined with stages 34 to 39 - cadence, window, "
            "resolution, centring and launch time each tested and each leaving "
            "the input rejected - the evidence now points at the input itself: "
            "full-disk 193 and 211 A block means carry no usable signal for "
            "these targets at these horizons."
        )
    if mt_c["n_wins"] or mt_c["n_losses"]:
        return (
            "It establishes that **content is not the binding constraint at the "
            "pre-registered threshold**: the probe moves "
            f"{mt_c['n_wins']} of {n_tasks} tasks materially in one direction "
            f"and {mt_c['n_losses']} in the other, but no parameter reaches two "
            "wins, so nothing is kept for content. Against the tabular "
            f"baseline the correctly-paired arm wins {mt_t['n_wins']} and loses "
            f"{mt_t['n_losses']}, which is stage 38's measurement reproduced."
        )
    return (
        "It establishes that **the content question is now measured rather "
        f"inferred**: on all {n_tasks} tasks the correctly-paired frame and a "
        "shuffled one are indistinguishable under the pre-registered "
        "materiality floor, while against the tabular baseline the arm wins "
        f"{mt_t['n_wins']} and loses {mt_t['n_losses']}. After cadence, "
        "window, resolution, centring and launch time have each been tested, "
        "the last candidate reason for the image input's failure - that "
        "full-disk 193 and 211 A block means carry no usable signal - is a "
        "measurement here, not an inference."
    )


def _write_report(d: dict, md: Path) -> None:
    """Render `reports/AIA_IMAGE_CONTENT.md` as a pure function of the artefact.

    Every number below is read from `d`, so the report can be regenerated from
    the committed JSON alone (DEC-044) and no wording can claim more than the
    measurement says.
    """
    tasks = list(d["tasks"].values())
    n_tasks = len(tasks)
    n_test = tasks[0]["n_test"]
    n_h = d["alignment"]["horizons_h"]
    cmp_c, cmp_t = d["align_fc_vs_shuffle"], d["align_fc_vs_tabular"]
    mt_c, mt_t = cmp_c["materiality"], cmp_t["materiality"]
    design, shuf, al = d["design"], d["shuffle"], d["alignment"]
    repro = d["reproduction"]
    gaps_c = sorted(t["align_fc_vs_shuffle"]["delta_mae"] for t in tasks)
    gaps_t = sorted(t["align_fc_vs_tabular"]["delta_mae"] for t in tasks)
    med_c = gaps_c[len(gaps_c) // 2]
    med_t = gaps_t[len(gaps_t) // 2]

    kept_c = _names(cmp_c, "verdict_material", "keep_image_input")
    rej_c = _names(cmp_c, "verdict_material", "reject_image_input")
    mixed_c = _names(cmp_c, "verdict_material", "mixed")
    kept_t = _names(cmp_t, "verdict_material", "keep_image_input")
    rej_t = _names(cmp_t, "verdict_material", "reject_image_input")
    headline = _headline(mt_c, mt_t, kept_c, rej_c, mixed_c, kept_t, rej_t,
                         n_tasks)
    establishes = _establishes(mt_c, mt_t, kept_c, rej_c, mixed_c, kept_t,
                               n_tasks)

    lines = [
        "# AIA content probe: does the frame's content carry usable signal "
        "(DEC-058)",
        "",
        "Stages 34 to 39 rejected AIA imagery as a direct model input at daily "
        "cadence, at 6-hourly cadence, with a three-frame window, at 128x128 "
        "resolution, with the frame centred on the forecast horizon and with "
        "the frame taken at an observed CME launch. Every one of them kept the "
        "same thing fixed: **the row reads the frame that belongs to it.** "
        "Stage 39's report therefore closes on an inference - that full-disk "
        "193 and 211 A block means may carry no usable signal for L1 solar wind "
        "at 1-24 h - and says so itself, as a claim about the features rather "
        "than about the architecture.",
        "",
        "This stage measures it with a shuffle control: the same frames, the "
        "same rows, the same network, only the pairing destroyed.",
        "",
        "## Design",
        "",
        "Three arms on one row set:",
        "",
        "* `tabular` - the 64 tabular features, no imagery;",
        "* `align_fc` - `fusion`, one frame at `t + h - 1 AU/v(t)`: stage 39's "
        "arm, reproduced here as an anchor;",
        "* `shuffle` - `fusion`, **the same frames** `align_fc` reads, with the "
        "row-to-frame pairing permuted within each split.",
        "",
        "Both image arms use the same `fusion` kind, so the parameter count is "
        "identical by construction "
        f"({design['align_fc']['total_params']:,} in both, of which "
        f"{design['align_fc']['branch_params']:,} in the branch) and the stage "
        "aborts if that stops being true. The z-score is the transform stages "
        "38 and 39 used, so `align_fc` reproduces stage 39 and both arms are "
        "scored against identical statistics. Rows are stages 35 to 39's "
        "exactly "
        f"({d['rows']['kept']['train']:,} train / {d['rows']['kept']['val']:,} "
        f"val / {d['rows']['kept']['test']:,} test), and neither image index "
        "takes part in the keep rule.",
        "",
        "**The permutation is fixed before the run and asserted at run time.** "
        f"Seed `{design['shuffle']['seed']}`, drawn **once per split** over the "
        "kept rows of that split only, so no frame crosses a split boundary and "
        "each split's frame distribution is unchanged; the same position "
        "permutation is applied to every horizon and reused for both model "
        "seeds, so no horizon and no seed gets a luckier draw. The stage aborts "
        "if a split's frame multiset changes or if fewer than "
        f"{design['shuffle']['min_changed_pct_threshold']:.0f} % of rows "
        "actually move; the observed minimum across horizons is "
        f"{shuf['changed_pct_min']:.4f} %. "
        f"{shuf['fixed_points_total']} rows across all horizons keep their own "
        "frame by coincidence - what a random permutation of this size produces, "
        "counted rather than assumed away.",
        "",
        f"The alignment itself is causal and asserted: min tau "
        f"{al['min_tau_h']:.1f} h against a {al['max_horizon_h']} h horizon, "
        f"max instant offset {al['max_inst_offset_h']:+.1f} h, and "
        f"{al['fallbacks_total']} of {al['index_values']:,} index values "
        f"({al['fallback_pct']:.4f} %) found no frame inside the 7-day tolerance "
        "and fell back to the current instant, counted rather than absorbed.",
        "",
        "## What the shuffle actually does",
        "",
        "| Horizon | Rows permuted | Fixed points | Rows changed | Frames "
        "(true) | Frames (shuffled) | Multiset preserved |",
        "|---|---|---|---|---|---|---|",
    ]
    for h in n_h:
        s = shuf["per_horizon"][str(h)]
        lines.append(
            f"| +{h} h | {s['rows']:,} | {s['fixed_points']} | "
            f"{s['changed_pct']:.4f} % | {s['unique_frames_true']} | "
            f"{s['unique_frames_shuffled']} | "
            f"{'yes' if s['multiset_preserved'] else 'NO'} |"
        )
    lines += [
        "",
        "The two image arms therefore see **the same frames in the same "
        "split**; only which row reads which of them differs. That is what "
        "makes `align_fc - shuffle` a statement about the pairing and nothing "
        "else.",
        "",
        "## The two comparisons",
        "",
        f"**Content probe** ({mt_c['floor_pct']} % floor) asks whether the "
        "correctly-paired frame beats a shuffled one, holding rows, frames, "
        "seeds, branch, head and parameter count fixed. This is the decisive "
        "comparison.",
        "",
        f"**Against the tabular baseline** ({mt_t['floor_pct']} % floor) is the "
        "standing image-against-baseline measurement, taken in this run so that "
        "all three arms appear under the same pre-registered labels. Because "
        "`tabular` and `align_fc` are stage 39's arms unchanged, it reproduces "
        "the previous measurement by construction - the reproduction section "
        "below says how exactly.",
        "",
        "`shuffle - tabular` is deliberately **not** classified a third time: it "
        "is exactly the difference of the two deltas above, and a third "
        "classification would be a third chance to find something.",
        "",
        "## Result",
        "",
        f"**Content probe:** {mt_c['n_wins']} of {n_tasks} tasks improve by a "
        f"material amount for the correctly-paired arm and {mt_c['n_losses']} "
        "degrade, where material means |delta MAE| >= "
        f"{mt_c['floor_pct']} % of the shuffled arm's MAE. "
        f"{_direction(med_c, 'the paired arm', 'the shuffled arm')}.",
        "",
        f"**Against the tabular baseline:** {mt_t['n_wins']} of {n_tasks} tasks "
        f"improve materially and {mt_t['n_losses']} degrade; "
        f"{_direction(med_t, 'the paired arm', 'tabular')}.",
        "",
        "| Task | MAE tabular | MAE paired | MAE shuffled | R2 tabular | "
        "R2 paired | R2 shuffled | paired - tabular | paired - shuffled | "
        "Favours vs tabular | Favours vs shuffled |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in sorted(tasks, key=lambda v: (v["param"], v["horizon_h"])):
        name = f"{_esc(LABEL.get(t['param'], t['param']))} +{t['horizon_h']} h"
        lines.append(
            f"| {name} | {t['mae_tabular']:.4f} | {t['mae_align_fc']:.4f} "
            f"| {t['mae_shuffle']:.4f} | {t['r2_tabular']:.4f} "
            f"| {t['r2_align_fc']:.4f} | {t['r2_shuffle']:.4f} "
            f"| {t['align_fc_vs_tabular']['delta_mae']:+.4f} "
            f"| {t['align_fc_vs_shuffle']['delta_mae']:+.4f} "
            f"| {t['align_fc_vs_tabular']['favours']} "
            f"| {t['align_fc_vs_shuffle']['favours']} |")

    lines += [
        "",
        "### The two pre-registered comparisons, summarised",
        "",
        "| Comparison | Floor | Material wins | Material losses | Median delta "
        "MAE | Kept for |",
        "|---|---|---|---|---|---|",
        f"| `align_fc` vs `shuffle` (content probe) | {mt_c['floor_pct']} % | "
        f"{mt_c['n_wins']} | {mt_c['n_losses']} | {med_c:+.4f} | "
        f"{kept_c or '-'} |",
        f"| `align_fc` vs `tabular` | {mt_t['floor_pct']} % | {mt_t['n_wins']} | "
        f"{mt_t['n_losses']} | {med_t:+.4f} | {kept_t or '-'} |",
        "",
        "## Verdict",
        "",
        "The verdict names below are the pre-registered stage-18 labels, kept "
        "verbatim from stages 34 to 39 so the stages stay comparable. Under the "
        "first heading they describe **the pairing**: `keep_image_input` means "
        "the correctly-paired frame is materially better than a shuffled one. "
        "Under the second they have their usual meaning.",
        "",
        "**Content probe, correctly paired against shuffled** (material "
        "reading, the one to quote):",
        "",
    ]
    for p, v in sorted(_verdicts(cmp_c).items()):
        lines.append(f"* **{LABEL.get(p, p)}** - `{v['verdict_material']}` "
                     f"({v['material_wins']} material win(s), "
                     f"{v['material_losses']} material loss(es) of {len(n_h)} "
                     "horizons)")
    lines += [
        "",
        _summary(mt_c, n_tasks),
        "",
        "**The correctly-paired arm, against the tabular baseline**:",
        "",
    ]
    for p, v in sorted(_verdicts(cmp_t).items()):
        lines.append(f"* **{LABEL.get(p, p)}** - `{v['verdict_material']}` "
                     f"({v['material_wins']} material win(s), "
                     f"{v['material_losses']} material loss(es) of {len(n_h)} "
                     "horizons)")
    lines += [
        "",
        _summary(mt_t, n_tasks),
        "",
        headline,
        "",
        "## What this does and does not establish",
        "",
        establishes,
        "",
        "It does **not** establish that imagery cannot help in principle. Two "
        "limits remain outside this stage:",
        "",
        "1. **Capacity.** The branch is stage 38's, at "
        f"{design['align_fc']['branch_params']:,} parameters by construction. A "
        "content signal too weak for this encoder to read would show up here as "
        "no signal at all; a larger branch is a separate experiment with its own "
        "parameter count and cannot be an equal-capacity ablation.",
        "2. **Wavelength and field of view.** This stage varies the pairing, "
        "not the imagery: full-disk 193 and 211 A block means at 64x64, as in "
        "stages 35 to 39. A different channel, a different instrument or a "
        "crop around the active region is a different input and is not tested "
        "here.",
        "",
        "## Reproduction",
        "",
    ]
    if repro.get("available"):
        for a in repro["arms"]:
            lines.append(
                f"* `{a['arm']}` lands within {a['max_abs_delta_mae']:.2e} of MAE "
                f"of stage 39's `{a['arm']}` arm over {a['n_matched']} matched "
                f"fits."
            )
        lines += [
            "",
            "The anchor was also checked before any fit was spent: `align_fc`'s "
            "index agrees with stage 38's `corrected_image_index` on every row "
            f"of every horizon ({repro.get('index_max_rows_differing', 0)} rows "
            "differ). So this build reproduces the previous one where the arms "
            "overlap, and `align_fc - shuffle` is a pairing comparison rather "
            "than a re-run of an arm that had quietly drifted.",
        ]
    else:
        lines += [
            "",
            "The stage-39 anchors were not available to compare against, so the "
            "arms of this stage are not cross-checked against the previous "
            "build.",
        ]
    lines += [
        "",
        "Kernels run deterministically (`cudnn.deterministic`, "
        "`use_deterministic_algorithms(True, warn_only=True)`), as in stages 34 "
        "to 39. Both image caches are rebuilt from the raw FITS files when "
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
