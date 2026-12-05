"""Stage 37 - does image resolution rescue the image input? (DEC-052)

Stages 34, 35 and 36 rejected AIA imagery as a direct model input at daily
cadence, at 6-hourly cadence, and with a three-frame window. All three fed the
encoder 64x64 block means of the full-disk image: a 4096x4096 frame averaged
down 64 pixels per side, which keeps the overall brightness of the disc and
throws away the active-region loops, sigmoids and filament detail that are the
part of the image a physicist would actually read. The report for stage 36 left
resolution as the first of three untouched limits. This stage tests it.

Three arms, one row set, one parameter count:

  tabular  the 64 tabular features, no imagery (the baseline);
  res64    fusion, one 64x64 frame: exactly stage 35's `six_hourly` arm, so it
           is the reproduction anchor as well as the comparison arm;
  res128   fusion128, one 128x128 frame, four times the pixels, with the first
           convolution at stride 4 instead of 2.

The stride is the whole design. 128/4 = 64/2 = 32, so both arms build the same
32x32 feature map from the same 16 5x5 filters, every downstream layer has the
same shape, and the parameter count is bit-for-bit identical - only the pixel
scale differs. A win therefore cannot be explained by capacity, and a loss
cannot be dismissed as one: this is a resolution ablation, not a bigger model.

Comparisons, both under the pre-registered stage-18 rule with the stage-34
materiality floor of 0.5 % of the base arm's MAE:

  res128 - tabular  does imagery help at all once the encoder can see the
                    active region?
  res128 - res64    does resolution help, holding rows, seeds, branch, head and
                    parameter count fixed?

Artefacts:
  results/exp_24_aia_resolution/aia_resolution.csv
  results/exp_24_aia_resolution/aia_resolution.json
  reports/AIA_IMAGE_RESOLUTION.md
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
ARMS = ("tabular", "res64", "res128")
ARMS_BY_KIND = {"tabular": "tabular", "res64": "fusion", "res128": "fusion128"}
MAX_EPOCHS = 30
PATIENCE = 5
BATCH = 512
LR = 1e-3
DRAWS = 2000
# unchanged from stages 34 to 36, and for the same reason (DEC-048): a paired
# bootstrap on >50k rows resolves effects far below anything that matters.
FLOOR_PCT = 0.5

LABEL = {
    "flow_speed_kms": "Vsw",
    "proton_density_cm3": "Np",
    "b_field_mag_avg_nt": "|B|",
    "bz_gsm_nt": "Bz",
}


def _standardise_inplace(images: np.ndarray, used: np.ndarray) -> np.ndarray:
    """Per-channel z-score from the frames the training rows actually use."""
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
    """b - a on the mean-of-seeds absolute error, in the stage-34/35/36 shape."""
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
    """Parameter count and first-convolution stride, measured from the model.

    The stage's central claim is that `res128` and `res64` differ only in pixel
    scale, so both halves of that claim are read off the instantiated network
    rather than asserted in prose.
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
    six128 = P["processed"] / "aia_images_6h_128.npz"
    out = P["results"] / "exp_24_aia_resolution"
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 37 - AIA resolution ablation: 64x64 vs 128x128 (DEC-052)",
          flush=True)
    print("=" * 70, flush=True)

    for cache, roots, name, px in (
        (daily, {193: Path(P["aia_193"]), 211: Path(P["aia_211"])}, "daily", 64),
        (six64, {193: Path(P["aia_193_6h"]), 211: Path(P["aia_211_6h"])},
         "6-hourly 64 px", 64),
        (six128, {193: Path(P["aia_193_6h"]), 211: Path(P["aia_211_6h"])},
         "6-hourly 128 px", 128),
    ):
        if not cache.exists():
            print(f"[37] {name} cache missing; building it from "
                  f"{list(roots.values())}", flush=True)
            made = A.build_cache(roots, cache, pixels=px)
            print(f"[37] built {made['n_frames']} frames, cadence "
                  f"{made['cadence_hours']} h, {made['first']} -> {made['last']}, "
                  f"{made['shape']}, {made['bytes'] / 1e6:.1f} MB", flush=True)

    man = json.loads((ddir / "manifest_core.json").read_text(encoding="utf-8"))
    cols = list(man["feature_cols"])

    d_dates, d_images = A.load_cache(daily)
    s64_dates, s64_images = A.load_cache(six64)
    s128_dates, s128_images = A.load_cache(six128)
    print(f"[37] daily cache    : {len(d_dates)} frames {d_dates[0]} -> {d_dates[-1]}",
          flush=True)
    print(f"[37] 64 px cache    : {len(s64_dates)} frames "
          f"{s64_dates[0]} -> {s64_dates[-1]} {s64_images.shape}", flush=True)
    print(f"[37] 128 px cache   : {len(s128_dates)} frames "
          f"{s128_dates[0]} -> {s128_dates[-1]} {s128_images.shape}", flush=True)

    # The two resolutions are built from the same roots, so they must cover the
    # same timestamps. Measuring that instead of assuming it: if a frame read
    # failed at one resolution, the arms would be aligned to different corpora
    # and `res64` would silently stop reproducing stage 35.
    parity = {
        "same_length": bool(len(s64_dates) == len(s128_dates)),
        "identical_timestamps": bool(
            len(s64_dates) == len(s128_dates) and (s64_dates == s128_dates).all()),
        "n_64": int(len(s64_dates)), "n_128": int(len(s128_dates)),
        "n_only_in_64": int(len(np.setdiff1d(s64_dates, s128_dates))),
        "n_only_in_128": int(len(np.setdiff1d(s128_dates, s64_dates))),
    }
    print(f"[37] cache parity: identical={parity['identical_timestamps']} "
          f"(only-64 {parity['n_only_in_64']}, only-128 {parity['n_only_in_128']})",
          flush=True)

    splits: dict[str, dict] = {}
    for name in ("train", "val", "test"):
        df = pd.read_parquet(ddir / f"ds_core_{name}.parquet")
        speed = df["flow_speed_kms"].to_numpy()
        splits[name] = {
            "df": df,
            "idx_d": A.causal_image_index(df["timestamp_utc"], speed, d_dates),
            "idx_64": A.causal_image_index(df["timestamp_utc"], speed, s64_dates),
            "idx_128": A.causal_image_index(df["timestamp_utc"], speed, s128_dates),
        }
        v = splits[name]
        print(f"[37] {name}: {len(df):,} rows, daily {float((v['idx_d'] >= 0).mean()):.4f}, "
              f"64 px {float((v['idx_64'] >= 0).mean()):.4f}, "
              f"128 px {float((v['idx_128'] >= 0).mean()):.4f}", flush=True)

    # The row set of stages 34, 35 and 36 exactly: a frame must exist in all
    # three caches. Including the daily cache is what makes `res64` an exact
    # reproduction of stage 35's `six_hourly` arm rather than a near one - that
    # arm was kept only where a daily frame also existed.
    keep = {k: np.flatnonzero((v["idx_d"] >= 0) & (v["idx_64"] >= 0)
                              & (v["idx_128"] >= 0))
            for k, v in splits.items()}
    n_kept = {k: int(len(v)) for k, v in keep.items()}
    n_dropped = {k: int(len(splits[k]["df"]) - len(keep[k])) for k in splits}
    print(f"[37] rows kept: {n_kept} (dropped {n_dropped})", flush=True)

    offsets, start = {}, 0
    for k in ("train", "val", "test"):
        offsets[k] = start
        start += len(splits[k]["df"])
    tr = keep["train"] + offsets["train"]
    va = keep["val"] + offsets["val"]
    te = keep["test"] + offsets["test"]

    x_tab = np.vstack([splits[k]["df"][cols].to_numpy(np.float32)
                       for k in ("train", "val", "test")])
    x_tab = np.nan_to_num(x_tab, nan=0.0, posinf=0.0, neginf=0.0)
    idx_64 = np.concatenate([splits[k]["idx_64"] for k in ("train", "val", "test")])
    idx_128 = np.concatenate([splits[k]["idx_128"] for k in ("train", "val", "test")])

    # Each cache is z-scored over the frames its own training rows use. When the
    # timestamps match (checked above) the two index sets are the same set, so
    # the transform is derived from identical rows and only the pixels differ -
    # which is the ablation. `res64` then runs on stage 35's exact inputs.
    _standardise_inplace(s64_images, np.unique(idx_64[tr]))
    _standardise_inplace(s128_images, np.unique(idx_128[tr]))
    print(f"[37] tabular {x_tab.shape}, 64 px {s64_images.shape}, "
          f"128 px {s128_images.shape}", flush=True)

    m64, m128 = _model_shape("fusion"), _model_shape("fusion128")
    if m64["total_params"] != m128["total_params"]:
        raise SystemExit(
            f"[37] parameter counts differ ({m64['total_params']} vs "
            f"{m128['total_params']}): the resolution ablation would be a "
            "capacity comparison, which DEC-052 forbids")
    print(f"[37] params: 64 px {m64['total_params']} "
          f"(branch {m64['branch_params']}, stride {m64['first_stride']}), "
          f"128 px {m128['total_params']} "
          f"(branch {m128['branch_params']}, stride {m128['first_stride']})",
          flush=True)

    rows: list[dict] = []
    for_vs_tab: dict[str, dict] = {}
    for_vs_res: dict[str, dict] = {}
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

            res: dict[str, list[dict]] = {a: [] for a in ARMS}
            for seed in SEEDS:
                for arm in ARMS:
                    idx = idx_128 if arm == "res128" else idx_64
                    images = s128_images if arm == "res128" else s64_images
                    r = _fit_arm(arm, x_tab, y_res, cur, idx, tr, va, te,
                                 images, seed)
                    res[arm].append(r)
                    rows.append({"task": task, "param": param, "horizon_h": h,
                                 **{k: v for k, v in r.items() if k != "err"}})
                    print(f"[37] {task:<24} {arm:<8} seed {seed} "
                          f"MAE {r['test_MAE']:.4f} R2 {r['test_R2']:+.4f} "
                          f"({r['epochs']} ep, {r['train_seconds']:.0f}s)", flush=True)

            c_tab = _comparison(res, "tabular", "res128", param, h)
            c_res = _comparison(res, "res64", "res128", param, h)
            for_vs_tab[task] = dict(c_tab)
            for_vs_res[task] = dict(c_res)
            per_task[task] = {
                "param": param, "horizon_h": h, "n_test": int(len(te)),
                "mae_tabular": float(np.mean([r["test_MAE"] for r in res["tabular"]])),
                "mae_res64": float(np.mean([r["test_MAE"] for r in res["res64"]])),
                "mae_res128": float(np.mean([r["test_MAE"] for r in res["res128"]])),
                "r2_tabular": float(np.mean([r["test_R2"] for r in res["tabular"]])),
                "r2_res64": float(np.mean([r["test_R2"] for r in res["res64"]])),
                "r2_res128": float(np.mean([r["test_R2"] for r in res["res128"]])),
                "res128_vs_tabular": {k: c_tab[k] for k in
                                      ("delta_mae", "ci95", "significant", "favours")},
                "res128_vs_res64": {k: c_res[k] for k in
                                    ("delta_mae", "ci95", "significant", "favours")},
                "epochs": {a: float(np.mean([r["epochs"] for r in res[a]]))
                           for a in ARMS},
            }
            pt = per_task[task]
            print(f"[37] {task:<24} tab {pt['mae_tabular']:.4f} | 64 px "
                  f"{pt['mae_res64']:.4f} | 128 px {pt['mae_res128']:.4f} || "
                  f"128-tab {c_tab['delta_mae']:+.4f} ({c_tab['favours']}) | "
                  f"128-64 {c_res['delta_mae']:+.4f} ({c_res['favours']})",
                  flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(out / "aia_resolution.csv", index=False)

    # Stage 35's `six_hourly` arm is this stage's `res64` arm: same rows, same
    # seeds, same standardised frames, same code path. Measuring the agreement
    # is what makes `res128 - res64` a resolution comparison rather than a re-run.
    repro: dict = {"available": False}
    prev = P["results"] / "exp_22_aia_cadence" / "aia_cadence.csv"
    if prev.exists():
        old = pd.read_csv(prev)
        old = old[old["arm"] == "six_hourly"][["task", "seed", "test_MAE"]]
        now = table[table["arm"] == "res64"][["task", "seed", "test_MAE"]]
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
            print(f"[37] res64 arm vs stage-35 six_hourly arm: {len(merged)} matched "
                  f"fits, max |dMAE| {repro['max_abs_delta_mae']:.2e}", flush=True)

    cmp_tab = A.classify(for_vs_tab, FLOOR_PCT, better="res128", base="tabular")
    cmp_res = A.classify(for_vs_res, FLOOR_PCT, better="res128", base="res64")
    mt_tab, mt_res = cmp_tab["materiality"], cmp_res["materiality"]
    print(f"[37] res128 vs tabular: {mt_tab['n_wins']} material win(s), "
          f"{mt_tab['n_losses']} material loss(es)", flush=True)
    print(f"[37] res128 vs res64  : {mt_res['n_wins']} material win(s), "
          f"{mt_res['n_losses']} material loss(es)", flush=True)
    for tag, blk in (("tabular", cmp_tab), ("res64", cmp_res)):
        print(f"[37] vs {tag} verdicts: " + ", ".join(
            f"{LABEL.get(p, p)} {v['verdict_material']} "
            f"({v['material_wins']}w/{v['material_losses']}l)"
            for p, v in _verdicts(blk).items()), flush=True)
    for task, pt in per_task.items():
        pt["pct_vs_tabular"] = for_vs_tab[task]["pct_delta"]
        pt["material_vs_tabular"] = for_vs_tab[task]["material"]
        pt["pct_vs_res64"] = for_vs_res[task]["pct_delta"]
        pt["material_vs_res64"] = for_vs_res[task]["material"]

    doc = {
        "stage": 37,
        "decision": "DEC-052",
        "design": {
            "question": ("stages 34 to 36 fed the encoder 64x64 block means of a "
                         "4096x4096 full-disk image; does 128x128 rescue the "
                         "image input?"),
            "arms": {"tabular": "64 features, no imagery",
                     "res64": "fusion, one 64x64 frame (stage 35's six_hourly)",
                     "res128": ("fusion128, one 128x128 frame, first conv at "
                                "stride 4 so the feature map is unchanged")},
            "row_rule": ("a row is kept if a frame exists in all three caches "
                         "(daily, 6-hourly 64 px, 6-hourly 128 px), so all three "
                         "arms use exactly the row set of stages 34, 35 and 36"),
            "target": ("all arms predict the residual y - current value and add it "
                       "back before scoring, as stages 14, 34, 35 and 36 do"),
            "seeds": list(SEEDS), "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
            "batch": BATCH, "lr": LR,
            "floor_pct": FLOOR_PCT,
            "res64": m64, "res128": m128,
            "arms_list": list(ARMS),
            "alignment": ("latest frame at or before t - 1 AU / v(t), 7-day "
                          "tolerance, identical rule for both resolutions"),
            "comparisons": {"res128_vs_tabular":
                            "does imagery help once the encoder sees the pixels?",
                            "res128_vs_res64":
                            "does resolution help, rows and capacity fixed?"},
            "significance": f"paired moving-block bootstrap, 24 h blocks, {DRAWS} draws",
        },
        "cache_parity": parity,
        "caches": {
            "daily": {"frames": int(len(d_dates)), "first": str(d_dates[0]),
                      "last": str(d_dates[-1]), "pixels": 64},
            "res64": {"frames": int(len(s64_dates)), "first": str(s64_dates[0]),
                      "last": str(s64_dates[-1]), "pixels": 64,
                      "shape": list(s64_images.shape)},
            "res128": {"frames": int(len(s128_dates)), "first": str(s128_dates[0]),
                       "last": str(s128_dates[-1]), "pixels": 128,
                       "shape": list(s128_images.shape)},
        },
        "rows": {"kept": n_kept, "dropped": n_dropped},
        "reproduction": repro,
        "tasks": per_task,
        "res128_vs_tabular": cmp_tab,
        "res128_vs_res64": cmp_res,
        "compute": {
            "device": table["device"].iloc[0],
            "fits": int(len(table)),
            "total_train_seconds": float(table["train_seconds"].sum()),
            "median_epochs": {a: float(table[table["arm"] == a]["epochs"].median())
                              for a in ARMS},
        },
    }
    A.write_json(out / "aia_resolution.json", doc)
    _write_report(doc, P["reports"] / "AIA_IMAGE_RESOLUTION.md")
    print(f"[37] wrote {out / 'aia_resolution.json'}", flush=True)
    print(f"[37] wrote {P['reports'] / 'AIA_IMAGE_RESOLUTION.md'}", flush=True)
    print("STAGE 37 OK", flush=True)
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
    n_h = n_tasks // len(_verdicts(d["res128_vs_tabular"]))
    cmp_tab, cmp_res = d["res128_vs_tabular"], d["res128_vs_res64"]
    mt_tab, mt_res = cmp_tab["materiality"], cmp_res["materiality"]
    design, parity, repro = d["design"], d["cache_parity"], d["reproduction"]
    gaps_tab = sorted(t["res128_vs_tabular"]["delta_mae"] for t in tasks)
    gaps_res = sorted(t["res128_vs_res64"]["delta_mae"] for t in tasks)
    med_tab = gaps_tab[len(gaps_tab) // 2]
    med_res = gaps_res[len(gaps_res) // 2]

    kept_res = _names(cmp_res, "verdict_material", "keep_image_input")
    kept_tab = _names(cmp_tab, "verdict_material", "keep_image_input")
    rej_tab = _names(cmp_tab, "verdict_material", "reject_image_input")
    rej_res = _names(cmp_res, "verdict_material", "reject_image_input")

    if mt_tab["n_wins"] == 0 and mt_res["n_wins"] == 0:
        if mt_tab["n_losses"] or mt_res["n_losses"]:
            headline = (
                "So both readings are negative. Finer pixels do not beat the "
                "tabular baseline, and they do not beat the 64 px arm either: the "
                "resolution hypothesis that stage 36 left open is tested here and "
                "does not hold. The parameters whose material effects exist at all "
                f"are {rej_tab or rej_res or 'none'}, and they are losses rather "
                "than wins."
            )
        else:
            headline = (
                "So both readings are flat: no task moves by a material amount in "
                "either comparison, so quadrupling the pixel count changes nothing "
                "the tabular baseline does not already do, and the resolution "
                "hypothesis that stage 36 left open is tested here and does not "
                "hold."
            )
    elif kept_res:
        headline = (
            "So the finer pixels carry the image input part of the way: with the "
            "rows, the branch and the seeds held fixed, 128x128 beats 64x64 on "
            f"{mt_res['n_wins']} of {n_tasks} tasks by a material amount and loses "
            f"{mt_res['n_losses']}, which keeps {kept_res}. Against the tabular "
            f"baseline the same arm wins {mt_tab['n_wins']} and loses "
            f"{mt_tab['n_losses']}."
        )
    elif mt_res["n_wins"] > 0:
        headline = (
            "So resolution removes part of the damage without repairing it: with "
            "the rows and the capacity held fixed, 128x128 improves "
            f"{mt_res['n_wins']} of {n_tasks} tasks by a material amount against "
            f"the 64 px arm and loses {mt_res['n_losses']}, but no parameter "
            "reaches the two-win threshold, so nothing is kept. Against the "
            f"tabular baseline the same arm still wins {mt_tab['n_wins']} and loses "
            f"{mt_tab['n_losses']}."
        )
    else:
        headline = (
            "So resolution is material only against the tabular baseline, never "
            "against the 64 px arm: holding rows and capacity fixed it moves "
            f"{mt_res['n_wins']} tasks by a material amount and loses "
            f"{mt_res['n_losses']}, so how finely the image is sampled is not what "
            f"was missing. Against tabular it wins {mt_tab['n_wins']} and loses "
            f"{mt_tab['n_losses']}."
        )

    if kept_tab or kept_res:
        establishes = (
            "It establishes that **the image input can be made to work for some "
            "tasks when the encoder can see the active region**: the "
            f"pre-registered rule keeps imagery for {kept_tab or 'no parameter'} "
            "against tabular"
            + (f" and for {kept_res} against the 64 px arm" if kept_res else "")
            + "."
        )
    elif mt_res["n_wins"] > 0:
        establishes = (
            "It establishes that **finer pixels recover some of the damage and "
            "nothing more**: the resolution is material on "
            f"{mt_res['n_wins']} of {n_tasks} tasks with capacity held fixed, "
            f"with {mt_res['n_losses']} material losses, but the wins do not "
            "cluster on a parameter, so the two-win threshold is not reached and "
            "the image input remains rejected against the tabular baseline."
        )
    elif mt_tab["n_wins"] > 0:
        establishes = (
            "It establishes that **resolution is not what was missing**: against "
            f"tabular the 128 px arm wins {mt_tab['n_wins']} of {n_tasks} tasks "
            f"and loses {mt_tab['n_losses']}, while with rows and capacity held "
            f"fixed it moves {mt_res['n_wins']} tasks by a material amount and "
            "loses "
            f"{mt_res['n_losses']}. The gain therefore comes from imagery being "
            "present at all rather than from how finely it is sampled, and the "
            "pre-registered rule still keeps nothing."
        )
    else:
        establishes = (
            "It establishes that **the encoder's resolution is not the binding "
            "constraint**: quadrupling the pixel count changes nothing material on "
            f"any of the {n_tasks} tasks, so the image input stays rejected for a "
            "reason that is not how finely the frame is sampled. The remaining "
            "candidate reasons are the alignment instant and the branch's "
            "capacity, and the next stage can test one of them without re-treading "
            "this one."
        )

    def _summary(mt: dict) -> str:
        bit = (f"; largest loss {mt['max_loss_pct']:+.2f} % of MAE"
               if mt["n_losses"] else "")
        return (f"Across all {n_tasks} tasks: **{mt['n_wins']} material wins, "
                f"{mt['n_losses']} material losses**{bit}.")

    lines = [
        "# AIA resolution: 64x64 vs 128x128 (DEC-052)",
        "",
        "Stages 34, 35 and 36 rejected AIA imagery as a direct model input at "
        "daily cadence, at 6-hourly cadence, and with a three-frame window. All "
        "three fed the encoder 64x64 block means of a 4096x4096 full-disk frame: "
        "enough to keep the disc's brightness, not enough to show an active "
        "region. Stage 36's report named resolution as the first of three "
        "untouched limits. This stage tests that limit instead of describing it.",
        "",
        "## Design",
        "",
        "Three arms on one row set:",
        "",
        "* `tabular` - the 64 tabular features, no imagery;",
        "* `res64` - `fusion`, one 64x64 frame: the same arm as stage 35's "
        "`six_hourly`, so it is the reproduction anchor as well as the "
        "comparison arm;",
        "* `res128` - `fusion128`, one 128x128 frame: four times the pixels, "
        "with the first convolution at stride 4 instead of 2.",
        "",
        "The stride is the whole design. 128/4 = 64/2 = 32, so both arms build "
        f"the same 32x32 feature map from the same "
        f"{design['res64']['first_filters']} filters of "
        f"{design['res64']['first_kernel']}x{design['res64']['first_kernel']}, "
        "every downstream layer has the same shape, and the parameter count is "
        f"bit-for-bit identical ({design['res128']['total_params']:,} in both, of "
        f"which {design['res64']['branch_params']:,} in the branch). A win cannot "
        "be explained by capacity and a loss cannot be dismissed as one: this is "
        "a resolution ablation, not a bigger model. Both halves of that claim are "
        "read off the instantiated networks at run time and the stage aborts if "
        "they disagree.",
        "",
        f"Rows, features, head, optimiser, seeds, the {design['max_epochs']}-epoch "
        f"budget, the early-stopping rule (validation MAE, patience "
        f"{design['patience']}) and the residual target `y - current value` are "
        "identical across arms. A row is kept only if a frame exists in all three "
        f"caches ({d['rows']['kept']['train']:,} train / "
        f"{d['rows']['kept']['val']:,} val / {d['rows']['kept']['test']:,} test), "
        "which is exactly the row set of stages 34, 35 and 36 - the daily cache "
        "takes part in the rule so that `res64` reproduces stage 35 rather than "
        "nearly reproducing it.",
        "",
        "The two resolutions are built from the same raw FITS files and cover "
        "the same "
        + (f"{d['caches']['res64']['frames']:,} timestamps"
           if parity["identical_timestamps"]
           else (f"different frame sets (64 px only {parity['n_only_in_64']}, "
                 f"128 px only {parity['n_only_in_128']})"))
        + ", so one alignment path serves both and each cache is z-scored over "
        "the frames its own training rows use. Only the pixels differ.",
        "",
        "## The two comparisons",
        "",
        f"**128 px against tabular** ({mt_tab['floor_pct']} % floor) asks whether "
        "imagery helps at all once the encoder can see the active region. "
        f"**128 px against 64 px** ({mt_res['floor_pct']} % floor) asks whether "
        "resolution is what was missing, holding rows, seeds, branch, head and "
        "parameter count fixed.",
        "",
        "## Result",
        "",
        f"**Against the tabular baseline:** {mt_tab['n_wins']} of {n_tasks} tasks "
        f"improve by a material amount and {mt_tab['n_losses']} degrade materially, "
        f"where material means |delta MAE| >= {mt_tab['floor_pct']} % of the base "
        f"arm's MAE. On MAE itself, "
        f"{_direction(med_tab, 'the 128 px arm', 'tabular')}.",
        "",
        f"**Against the 64 px arm:** {mt_res['n_wins']} of {n_tasks} tasks improve "
        f"materially and {mt_res['n_losses']} degrade; "
        f"{_direction(med_res, 'the 128 px arm', 'the 64 px arm')}.",
        "",
        "| Task | MAE tabular | MAE 64 px | MAE 128 px | R2 tabular | R2 64 px "
        "| R2 128 px | 128 - tabular | 128 - 64 px | Favours vs tabular "
        "| Favours vs 64 px |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in sorted(tasks, key=lambda v: (v["param"], v["horizon_h"])):
        name = f"{_esc(LABEL.get(t['param'], t['param']))} +{t['horizon_h']} h"
        lines.append(
            f"| {name} | {t['mae_tabular']:.4f} | {t['mae_res64']:.4f} "
            f"| {t['mae_res128']:.4f} | {t['r2_tabular']:.4f} | {t['r2_res64']:.4f} "
            f"| {t['r2_res128']:.4f} | {t['res128_vs_tabular']['delta_mae']:+.4f} "
            f"| {t['res128_vs_res64']['delta_mae']:+.4f} "
            f"| {t['res128_vs_tabular']['favours']} "
            f"| {t['res128_vs_res64']['favours']} |")

    lines += [
        "",
        "## Verdict",
        "",
        "The verdict names below are the pre-registered stage-18 labels, kept "
        "verbatim from stages 34 to 36 so the stages stay comparable. Under the "
        "second heading they refer to the **resolution of the frame**, not to "
        "imagery as such: `keep_image_input` there means 128x128 is materially "
        "better than 64x64.",
        "",
        "**Imagery at 128 px, against the tabular baseline** (material reading, "
        "the one to quote):",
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
        "**Resolution, with rows and capacity held fixed** (128 px minus 64 px):",
        "",
    ]
    for p, v in _verdicts(cmp_res).items():
        lines.append(f"* **{LABEL.get(p, p)}** - `{v['verdict_material']}` "
                     f"({v['material_wins']} material win(s), "
                     f"{v['material_losses']} material loss(es) of {n_h} horizons)")
    lines += [
        "",
        _summary(mt_res),
        "",
        headline,
        "",
        "## What this does and does not establish",
        "",
        establishes,
        "",
        "It does **not** establish that imagery cannot help in principle. Two "
        "limits are untouched by this stage and each is a separate experiment:",
        "",
        "1. **Order.** The encoder still sees one frame per row, so it cannot see "
        "how the corona changed on the way to the eruption. A temporal encoder "
        "would test motion rather than context - and stage 36 showed that giving "
        "the same branch three mean-pooled frames is not enough either.",
        "2. **Association.** The frame is centred on a point estimate of launch "
        "time built from the speed measured at L1; a CME that propagates very "
        "differently from that estimate is still mis-centred, at any resolution.",
        "3. **Capacity.** The branch is fixed at "
        f"{design['res64']['branch_params']:,} parameters by construction, "
        "because changing it would confound this comparison. Whether a larger "
        "encoder reads the pixels better is a separate experiment.",
        "",
        "## Reproduction",
        "",
        "Kernels run deterministically (`cudnn.deterministic`, "
        "`use_deterministic_algorithms(True, warn_only=True)`), as in stages 34 "
        "to 36. The 128 px cache is rebuilt from the raw FITS files when absent "
        "and is not committed; it is not committed because it is 1.3 GB of "
        "derived float16, not because it cannot be regenerated.",
        "",
        (f"The cross-check from the other side is the same claim: the `res64` arm "
         f"lands within {repro['max_abs_delta_mae']:.2e} of MAE of stage 35's "
         f"`six_hourly` arm over {repro['n_matched']} matched fits, so this build "
         f"reproduces the previous one where they overlap."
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
