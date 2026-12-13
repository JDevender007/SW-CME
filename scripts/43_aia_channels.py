"""Stage 43 - the DEC-065 wavelength gate: does adding five EUV channels help? (DEC-066)

Stages 34 to 42 asked every input-side question the 193/211 line could answer -
cadence, temporal window, resolution, centring, launch-time association,
row-to-frame pairing, encoder capacity and field of view - and each came back
reject or no-gain. DEC-061 and DEC-063 recorded wavelength as the one question
left open; DEC-064 acquired the five remaining channels and DEC-065 locked
training to 193/211 until a measurement shows another wavelength raises
accuracy. This stage is that measurement, pre-registered as DEC-066.

Design (identical to stage 34 except for the channel axis):

  * one cache, `aia_images_7ch_64.npz`, holds all seven daily channels in
    ascending order (94, 131, 171, 193, 211, 304, 335); a timestamp enters it
    only when every channel has a readable frame, and the file records its own
    channel order;
  * three arms are fitted on exactly the rows whose causal alignment lands on a
    joint frame: `tabular` (64 features, no imagery), `fusion2` (the 193/211
    planes sliced out of the same frames) and `fusion7` (all seven planes);
  * same splits, same rows, seeds 42/43, residual target, head, optimiser, 30
    epochs, patience 5, batch 512, lr 1e-3, per-channel standardisation fitted
    on the frames the training rows use, causal alignment
    `t - 1 AU / v(t)` with the 7-day tolerance;
  * paired moving-block bootstrap (24 h blocks, 2,000 draws) and the 0.5 %
    materiality floor, both borrowed unchanged from stage 34.

The DEC-065 gate is the `fusion7 against fusion2` comparison: same frames,
same rows, only the channel axis differs, so a win is a channel win and cannot
be an imagery-presence win (stage 34 measured that) or a capacity win (five
planes cost exactly 5x16x25 = 2,000 weights, and DEC-062 measured a 3.95x
wider branch as reject/no-gain). Adoption follows the pre-registered rule in
DEC-066: per parameter, the channels enter training only on
`keep_image_input`; the probe succeeds as a whole at two of four parameters.

Prerequisite: `download_manifest_channels.csv` must hold 28,560 rows with 0
failed, so the measurement runs on the full acquisition rather than on a
partial tree that a later download would silently invalidate.

Artefacts:
  results/exp_30_aia_channels/aia_channels.csv   one row per task x arm x seed
  results/exp_30_aia_channels/aia_channels.json  comparisons, verdicts, adoption
  reports/AIA_CHANNELS.md                        the human-readable result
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
ARMS = ("tabular", "fusion2", "fusion7")
# ascending, and the order the cache stores its planes in (DEC-066)
CH7 = (94, 131, 171, 193, 211, 304, 335)
CH2 = (193, 211)
MAX_EPOCHS = 30
PATIENCE = 5
BATCH = 512
LR = 1e-3
DRAWS = 2000
FLOOR_PCT = 0.5
# 5 channels x 5,712 days (DEC-064); the manifest is complete when every one
# has been attempted at least once and nothing is left in `failed`
EXPECTED_MANIFEST_ROWS = 28560

ARMS_BY_KIND = {"tabular": "tabular", "fusion2": "fusion", "fusion7": "fusion"}
CHANNELS_BY_ARM = {"tabular": CH2, "fusion2": CH2, "fusion7": CH7}

LABEL = {
    "flow_speed_kms": "Vsw",
    "proton_density_cm3": "Np",
    "b_field_mag_avg_nt": "|B|",
    "bz_gsm_nt": "Bz",
}


def _check_download_complete(P: dict) -> dict:
    """DEC-066's prerequisite: full acquisition, nothing left failed.

    A partial tree would still produce a comparable three-arm result, but on a
    row set no later download could reproduce, and the gate would then depend
    on when the stage happened to run. Refusing is the only honest option.
    """
    path = P["dataset_root"] / "download_manifest_channels.csv"
    if not path.exists():
        raise SystemExit(
            f"[43] ABORT: {path} is missing - run scripts/download_aia_channels.py "
            "first (DEC-066 requires the full acquisition)")
    m = pd.read_csv(path)
    counts = m["status"].value_counts().to_dict() if len(m) else {}
    failed = int(counts.get("failed", 0))
    info = {"rows": int(len(m)), "verified": int(counts.get("verified", 0)),
            "missing": int(counts.get("missing", 0)), "failed": failed}
    if info["rows"] != EXPECTED_MANIFEST_ROWS or failed:
        raise SystemExit(
            "[43] ABORT: the channel download is not complete "
            f"(rows {info['rows']:,}/{EXPECTED_MANIFEST_ROWS:,}, failed {failed}); "
            "resume it with `python scripts/download_aia_channels.py` - DEC-066 "
            "pre-registers this probe on the full acquisition only")
    print(f"[43] download manifest complete: {info['verified']:,} verified, "
          f"{info['missing']:,} archive-missing, 0 failed", flush=True)
    return info


def _standardise_images(images: np.ndarray, used_days: np.ndarray) -> np.ndarray:
    """Per-channel z-score fitted on the frames the training rows actually use."""
    sel = images[used_days]
    mu = sel.mean(axis=(0, 2, 3), keepdims=True)
    sd = sel.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    return ((images - mu) / sd).astype(np.float32)


def _fit_arm(arm: str, x_tab, y_res, cur, idx, tr, va, te, images, seed) -> dict:
    """Fit one arm on the residual `y - current value`, score on the real scale."""
    kind = ARMS_BY_KIND[arm]
    t0 = time.time()
    net, stats = A.train_one(kind, x_tab, idx, images, y_res, tr, va, seed=seed,
                             max_epochs=MAX_EPOCHS, patience=PATIENCE,
                             batch=BATCH, lr=LR, channels=CHANNELS_BY_ARM[arm])
    pred = A.predict(kind, net, x_tab, idx, images, te, stats, batch=4096) + cur[te]
    y_true = y_res[te] + cur[te]
    dt = time.time() - t0
    return {
        "arm": arm, "seed": seed,
        "test_MAE": A.mae(y_true, pred),
        "test_R2": A.r2(y_true, pred),
        "val_MAE": float(stats["best_val_mae"]),
        "epochs": int(stats["epochs"]),
        "train_seconds": round(dt, 2),
        "device": stats["device"],
        "err": np.abs(y_true - pred),
    }


def _comparison(res: dict, a: str, b: str, param: str, h: int) -> dict:
    """b - a on the mean-of-seeds absolute error, in the stage-34/35 shape.

    `mae_tabular` holds the *base* arm's MAE - the name is stage-34 legacy and
    `score_task` divides by it, so the materiality floor is a share of the arm
    being beaten, exactly as in stages 34 and 35.
    """
    err_a = np.mean([r["err"] for r in res[a]], axis=0)
    err_b = np.mean([r["err"] for r in res[b]], axis=0)
    boot = A.block_bootstrap_delta(None, err_a, err_b, block=24, draws=DRAWS,
                                   seed=42)
    d = {
        "param": param, "horizon_h": h,
        "mae_base": float(np.mean([r["test_MAE"] for r in res[a]])),
        "mae_test": float(np.mean([r["test_MAE"] for r in res[b]])),
        "mae_tabular": float(np.mean([r["test_MAE"] for r in res[a]])),
        "delta_mae": boot["delta_mae"], "ci95": boot["ci95"],
        "significant": boot["significant"],
        "favours": (b if boot["delta_mae"] < 0 else a) if boot["significant"]
        else "neither",
    }
    # pct_delta + material are part of the row, not a later decoration: the
    # report's material column reads them, and classify() is idempotent over
    # the same two fields (the stage-34/35 shape).
    return A.score_task(d, FLOOR_PCT, better=b, base=a)


def main() -> int:
    P = paths()
    ddir = P["processed"] / "v2"
    cache = P["processed"] / "aia_images_7ch_64.npz"
    out = P["results"] / "exp_30_aia_channels"
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 43 - wavelength gate: 193/211 against all seven channels "
          "(DEC-066)", flush=True)
    print("=" * 70, flush=True)

    manifest = _check_download_complete(P)

    roots = {ch: Path(P[f"aia_{ch}"]) for ch in CH7}
    if cache.exists():
        with np.load(cache) as z:
            stored = tuple(int(c) for c in z["channels"]) if "channels" in z else ()
        if stored != CH7:
            print(f"[43] cache holds {stored}, expected {CH7}; rebuilding",
                  flush=True)
            cache.unlink()
    made = None
    if not cache.exists():
        print(f"[43] building the seven-channel cache from {len(roots)} roots",
              flush=True)
        made = A.build_cache(roots, cache, channels=CH7)
        print(f"[43] cache: {made['n_frames']:,} frames, {made['n_days']:,} days "
              f"{made['first']} -> {made['last']}, {made['shape']}, "
              f"{made['bytes'] / 1e6:.1f} MB", flush=True)
    else:
        made = {"path": str(cache), "rebuilt": False}
        print(f"[43] using the existing cache {cache.name}", flush=True)

    man = json.loads((ddir / "manifest_core.json").read_text(encoding="utf-8"))
    cols = list(man["feature_cols"])

    dates, images = A.load_cache(cache)
    if len(dates) == 0:
        # an empty-roots build (seven-channel corpus absent from disk) leaves a
        # 0-frame cache that would trap every later run at the dates[0] print;
        # remove it and say why, instead of crashing with an IndexError
        cache.unlink(missing_ok=True)
        raise SystemExit(
            "[43] ABORT: seven-channel cache holds 0 frames - the DEC-064 daily "
            "corpus roots (94/131/171/304/335) are absent from disk. Restore the "
            "acquisition with scripts/download_aia_channels.py, then re-run. "
            "The empty cache was removed so it cannot trap later runs.")
    with np.load(cache) as z:
        cache_channels = tuple(int(c) for c in z["channels"])
    assert cache_channels == CH7, f"cache channel order {cache_channels} != {CH7}"
    print(f"[43] cache: {len(dates):,} frames {dates[0]} -> {dates[-1]}, "
          f"{images.shape}", flush=True)

    splits = {}
    for name in ("train", "val", "test"):
        df = pd.read_parquet(ddir / f"ds_core_{name}.parquet")
        idx = A.causal_image_index(df["timestamp_utc"], df["flow_speed_kms"].to_numpy(),
                                   dates)
        splits[name] = {"df": df, "img_idx": idx}
        print(f"[43] {name}: {len(df):,} rows, with_joint_frame "
              f"{float((idx >= 0).mean()):.4f}", flush=True)

    # rows kept by all three arms: those with a usable joint frame
    keep = {k: np.flatnonzero(v["img_idx"] >= 0) for k, v in splits.items()}
    n_kept = {k: int(len(v)) for k, v in keep.items()}
    n_dropped = {k: int(len(splits[k]["df"]) - len(keep[k])) for k in splits}
    print(f"[43] rows with a joint frame: {n_kept} (dropped {n_dropped})",
          flush=True)

    x_tab = np.vstack([splits[k]["df"][cols].to_numpy(np.float32)
                       for k in ("train", "val", "test")])
    x_tab = np.nan_to_num(x_tab, nan=0.0, posinf=0.0, neginf=0.0)
    img_idx = np.concatenate([splits[k]["img_idx"] for k in ("train", "val", "test")])

    offsets = {}
    start = 0
    for k in ("train", "val", "test"):
        offsets[k] = start
        start += len(splits[k]["df"])
    tr = keep["train"] + offsets["train"]
    va = keep["val"] + offsets["val"]
    te = keep["test"] + offsets["test"]
    images = _standardise_images(images, np.unique(img_idx[tr]))
    i2 = [CH7.index(193), CH7.index(211)]
    imgs_by_arm = {"tabular": images, "fusion2": images[:, i2],
                   "fusion7": images}
    print(f"[43] tabular {x_tab.shape}, images {images.shape}, "
          f"fusion2 slice {imgs_by_arm['fusion2'].shape}", flush=True)

    # the capacity bound DEC-066 pre-registers, asserted before any fit is spent
    n2 = sum(p.numel() for p in
             A.make_model("fusion", len(cols), channels=CH2).parameters())
    n7 = sum(p.numel() for p in
             A.make_model("fusion", len(cols), channels=CH7).parameters())
    n_tab_only = sum(p.numel() for p in A.make_model("tabular", len(cols)).parameters())
    if n7 - n2 != 5 * 16 * 25:
        raise SystemExit(f"[43] ABORT: the channel capacity delta is {n7 - n2}, "
                         "not the pre-registered 2,000")
    print(f"[43] parameters: tabular {n_tab_only:,}, fusion2 {n2:,}, "
          f"fusion7 {n7:,} (+{n7 - n2})", flush=True)

    rows: list[dict] = []
    per_task: dict[str, dict] = {}
    gate_rows: dict[str, dict] = {}
    tab_rows: dict[str, dict] = {}
    f2_rows: dict[str, dict] = {}
    ref = json.loads((P["results"] / "exp_03_trees" / "summary.json")
                     .read_text(encoding="utf-8"))["selected_test"]
    for param in C.PARAMS:
        for h in C.HORIZONS:
            task = f"{param}_{h}h"
            tcol = f"target_{param}_{h}h"
            y = np.concatenate([splits[k]["df"][tcol].to_numpy(np.float64)
                                for k in ("train", "val", "test")])
            cur = np.concatenate([splits[k]["df"][param].ffill().to_numpy(np.float64)
                                  for k in ("train", "val", "test")])
            # a handful of hours have no measurement at all: carry the last value
            # (causal) and fall back to the training median, never to a future row
            med = float(np.nanmedian(cur[:len(splits["train"]["df"])]))
            cur = np.where(np.isfinite(cur), cur, med)
            y = np.where(np.isfinite(y), y, cur)
            y_res = y - cur
            res: dict[str, list[dict]] = {a: [] for a in ARMS}
            for seed in SEEDS:
                for arm in ARMS:
                    r = _fit_arm(arm, x_tab, y_res, cur, img_idx, tr, va, te,
                                 imgs_by_arm[arm], seed)
                    res[arm].append(r)
                    rows.append({"task": task, "param": param, "horizon_h": h,
                                 **{k: v for k, v in r.items() if k != "err"}})
                    print(f"[43] {task:<24} {arm:<8} seed {seed} "
                          f"MAE {r['test_MAE']:.4f} R2 {r['test_R2']:+.4f} "
                          f"({r['epochs']} ep, {r['train_seconds']:.0f}s)",
                          flush=True)

            gate = _comparison(res, "fusion2", "fusion7", param, h)
            vs_tab = _comparison(res, "tabular", "fusion7", param, h)
            f2_tab = _comparison(res, "tabular", "fusion2", param, h)
            gate_rows[task] = dict(gate)
            tab_rows[task] = dict(vs_tab)
            f2_rows[task] = dict(f2_tab)
            per_task[task] = {
                "param": param, "horizon_h": h, "n_test": int(len(te)),
                "mae_tabular": float(np.mean([r["test_MAE"] for r in res["tabular"]])),
                "mae_fusion2": float(np.mean([r["test_MAE"] for r in res["fusion2"]])),
                "mae_fusion7": float(np.mean([r["test_MAE"] for r in res["fusion7"]])),
                "r2_tabular": float(np.mean([r["test_R2"] for r in res["tabular"]])),
                "r2_fusion2": float(np.mean([r["test_R2"] for r in res["fusion2"]])),
                "r2_fusion7": float(np.mean([r["test_R2"] for r in res["fusion7"]])),
                "gate": gate, "vs_tabular": vs_tab, "fusion2_vs_tabular": f2_tab,
                "mae_reference": float(ref[task]["MAE"]),
                "epochs_tabular": float(np.mean([r["epochs"] for r in res["tabular"]])),
                "epochs_fusion2": float(np.mean([r["epochs"] for r in res["fusion2"]])),
                "epochs_fusion7": float(np.mean([r["epochs"] for r in res["fusion7"]])),
            }
            print(f"[43] {task:<24} gate fus2 {gate['mae_base']:.4f} vs fus7 "
                  f"{gate['mae_test']:.4f} delta {gate['delta_mae']:+.4f} "
                  f"({100.0 * gate['delta_mae'] / gate['mae_tabular']:+.2f}%) "
                  f"CI [{gate['ci95'][0]:+.4f},{gate['ci95'][1]:+.4f}] "
                  f"-> {gate['favours']}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(out / "aia_channels.csv", index=False)

    # the DEC-065 gate decides adoption; the other two are context only
    scored_gate = A.classify(gate_rows, FLOOR_PCT, better="fusion7", base="fusion2")
    scored_tab = A.classify(tab_rows, FLOOR_PCT, better="fusion7", base="tabular")
    scored_f2 = A.classify(f2_rows, FLOOR_PCT, better="fusion2", base="tabular")

    gate_verdicts = scored_gate["per_param"]
    adopted = sorted(p for p, v in gate_verdicts.items()
                     if v["verdict_material"] == "keep_image_input")
    forbidden = sorted(p for p, v in gate_verdicts.items()
                       if v["verdict_material"] == "reject_image_input")
    success = len(adopted) >= 2
    adoption = {
        "rule": ("per parameter, the five channels enter training only on "
                 "`keep_image_input` (material); `reject_image_input` forbids "
                 "them; `mixed` and `no_material_effect` do not admit. The "
                 "probe succeeds as a whole at >= 2 of 4 parameters "
                 "(DEC-066)"),
        "per_param": {p: v["verdict_material"] for p, v in gate_verdicts.items()},
        "per_param_significance": {p: v["verdict"] for p, v in gate_verdicts.items()},
        "adopted": adopted, "forbidden": forbidden,
        "n_adopted": len(adopted), "success": success,
        "gate": "DEC-065",
    }

    summary = {
        "stage": 43,
        "decision": "DEC-066",
        "design": {
            "input": ("daily SDO/AIA synoptic FITS at 94, 131, 171, 193, 211, "
                      "304 and 335 A, 1024x1024 -> 64x64 block means, log1p"),
            "arms": ["tabular (64 features, MLP)",
                     "fusion2 (193/211 planes of the joint frames)",
                     "fusion7 (all seven planes of the same frames)"],
            "cache": str(cache),
            "channels": list(CH7),
            "target": ("all arms predict the residual y - current value and add "
                       "it back before scoring, the same residual form stage 14 "
                       "uses"),
            "reference": ("stage-14 selected tree model on the same test period, "
                          "copied from results/exp_03_trees/summary.json"),
            "seeds": list(SEEDS), "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
            "batch": BATCH, "lr": LR,
            "params": {"tabular": int(n_tab_only), "fusion2": int(n2),
                       "fusion7": int(n7)},
            "capacity_delta": int(n7 - n2),
            "alignment": ("latest frame at or before t - 1 AU / v(t), 7-day "
                          "tolerance (same rule as v2.aia.align_aia)"),
            "selection": ("none: all three arms share rows, seeds and epoch "
                          "budget; only the channel axis differs"),
            "significance": f"paired moving-block bootstrap, 24 h blocks, {DRAWS} draws",
            "materiality": (f"a difference counts only if |delta| >= {FLOOR_PCT} % of "
                            f"the base-arm MAE"),
            "rule": ("the DEC-065 gate: `fusion7 against fusion2` under the "
                     "stage-18 rule (DEC-009, DEC-048), material verdicts "
                     "decide adoption (DEC-066)"),
        },
        "prerequisites": manifest,
        "cache_build": made,
        "rows": {"kept": n_kept, "dropped": n_dropped},
        "tasks": per_task,
        "verdicts": {"gate": scored_gate, "vs_tabular": scored_tab,
                     "fusion2_vs_tabular": scored_f2},
        "adoption": adoption,
        "compute": {
            "device": table["device"].iloc[0] if len(table) else "unknown",
            "fits": int(len(table)),
            "total_train_seconds": round(float(table["train_seconds"].sum()), 1),
        },
    }
    A.write_json(out / "aia_channels.json", summary)
    _write_report(summary, ROOT / "reports" / "AIA_CHANNELS.md")

    print("[43] gate verdicts (material): " + ", ".join(
        f"{LABEL.get(p, p)} {v['verdict_material']} "
        f"({v['material_wins']}w/{v['material_losses']}l)"
        for p, v in gate_verdicts.items()), flush=True)
    print("[43] ADOPTED for training: "
          + (", ".join(LABEL.get(p, p) for p in adopted) if adopted else "none")
          + "; forbidden: "
          + (", ".join(LABEL.get(p, p) for p in forbidden) if forbidden else "none")
          + f"; probe success (>= 2 params): {success}", flush=True)
    print(f"[43] wrote {out}", flush=True)
    return 0


def _write_report(d: dict, md: Path) -> None:
    tasks = list(d["tasks"].values())
    n_test = tasks[0]["n_test"]
    gate = d["verdicts"]["gate"]
    vs_tab = d["verdicts"]["vs_tabular"]
    f2_tab = d["verdicts"]["fusion2_vs_tabular"]
    ado = d["adoption"]
    pr = d["prerequisites"]
    big = sorted((t for t in tasks if t["gate"]["material"] != "neither"),
                 key=lambda t: t["gate"]["delta_mae"] / t["gate"]["mae_tabular"])
    dir_bits = [f"{LABEL.get(t['param'], t['param'])} "
                f"{100.0 * t['gate']['delta_mae'] / t['gate']['mae_tabular']:+.1f} % "
                f"at {t['horizon_h']} h" for t in big]
    dir_txt = ", ".join(dir_bits) if dir_bits else "no task moves materially"
    n_win = gate and d["verdicts"]["gate"]["materiality"]["n_wins"]
    n_loss = d["verdicts"]["gate"]["materiality"]["n_losses"]

    if ado["success"]:
        decision = (
            "**The gate is met: the five additional channels enter training for "
            f"{', '.join(LABEL.get(p, p) for p in ado['adopted'])}.** Under "
            "DEC-065 that unlocks finishing the download and retraining on the "
            "wider input for those parameters; the other parameters stay on "
            "193/211 exactly as measured.")
    elif ado["adopted"]:
        decision = (
            f"**Partial: {', '.join(LABEL.get(p, p) for p in ado['adopted'])} "
            f"{'passes' if len(ado['adopted']) == 1 else 'pass'} the gate, but "
            f"fewer than two of four parameters do, so the probe as a whole "
            "does not succeed (DEC-066).** The channels enter training only "
            "for the parameter that kept, if at all.")
    else:
        decision = (
            "**The gate is not met: no parameter returns `keep_image_input` "
            "for `fusion7 against fusion2`, so under DEC-065 the five "
            "additional wavelengths stay out of training.**")

    lines = [
        "# Wavelength gate: 193/211 against all seven EUV channels (DEC-066)",
        "",
        "Stages 34 to 42 measured every input-side question the 193/211 line "
        "could answer and each came back reject or no-gain, leaving wavelength "
        "as the one open question (DEC-061, DEC-063). This stage is the "
        "measurement DEC-065 requires before another wavelength may enter "
        "training.",
        "",
        "## Design",
        "",
        "One cache holds all seven daily channels in ascending order "
        f"(`{', '.join(str(c) for c in d['design']['channels'])}` A); a "
        "timestamp enters it only when every channel has a readable frame, so "
        "all three arms see identical frames and identical rows:",
        "",
        "* `tabular` - the 64 features, no imagery;",
        "* `fusion2` - the 193/211 planes **sliced out of the same frames**;",
        "* `fusion7` - all seven planes of those frames.",
        "",
        "Everything else is held to stage 34: same splits, seeds 42/43, "
        "residual target, head, optimiser, 30 epochs, patience 5, batch 512, "
        "lr 1e-3, per-channel standardisation fitted on the frames the "
        "training rows use, causal alignment `t - 1 AU/v(t)` with the 7-day "
        "tolerance, paired moving-block bootstrap (24 h blocks, 2,000 draws) "
        f"and the {d['design']['materiality'].split('>=')[1].split('%')[0].strip()} "
        "% materiality floor.",
        "",
        f"Prerequisite met: the channel manifest holds {pr['rows']:,} rows "
        f"({pr['verified']:,} verified, {pr['missing']:,} the archive does not "
        "serve, 0 failed), so the measurement runs on the full acquisition "
        "(DEC-066).",
        "",
        f"Rows with a joint frame: train {d['rows']['kept']['train']:,}, "
        f"validation {d['rows']['kept']['val']:,}, test "
        f"{d['rows']['kept']['test']:,} (dropped "
        f"{d['rows']['dropped']['train']:,}/{d['rows']['dropped']['val']:,}/"
        f"{d['rows']['dropped']['test']:,}). All three arms use exactly these "
        "rows.",
        "",
        "## Capacity is pre-excluded",
        "",
        f"`fusion7` costs {d['design']['capacity_delta']:,} extra weights "
        f"({d['design']['params']['fusion2']:,} -> "
        f"{d['design']['params']['fusion7']:,} parameters, +"
        f"{100.0 * d['design']['capacity_delta'] / d['design']['params']['fusion2']:.1f} "
        "%) in the first convolution alone, and DEC-062 already measured a "
        "3.95x-wider branch as reject/no-gain - so a channel win cannot be a "
        "capacity win in disguise. The `fusion2` control on identical frames "
        "additionally separates channel content from the mere presence of "
        "imagery, which stage 34 measured separately.",
        "",
        "## The gate: fusion7 against fusion2",
        "",
        "`Delta` is MAE(fusion7) - MAE(fusion2): negative favours the extra "
        "channels. This comparison alone decides adoption; `Reference` is the "
        "stage-14 selected tree model, shown for context.",
        "",
        "| Task | MAE fusion2 | MAE fusion7 | Delta | Delta as % | 95 % CI | Favours | Material | Reference MAE |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _task, v in sorted(d["tasks"].items(),
                          key=lambda kv: (kv[1]["param"], kv[1]["horizon_h"])):
        g = v["gate"]
        lab = LABEL.get(v["param"], v["param"]).replace("|", "\\|")
        lines.append(
            f"| {lab} +{v['horizon_h']} h | {g['mae_base']:.4f} | "
            f"{g['mae_test']:.4f} | {g['delta_mae']:+.4f} | "
            f"{100.0 * g['delta_mae'] / g['mae_tabular']:+.2f} % | "
            f"[{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}] | {g['favours']} | "
            f"{g['material']} | {v['mae_reference']:.4f} |"
        )
    lines += [
        "",
        "## Decision (the DEC-065 gate)",
        "",
        decision,
        "",
        "Per parameter, material verdicts on `fusion7 against fusion2`:",
        "",
    ]
    for p, v in gate["per_param"].items():
        lines.append(f"* **{LABEL.get(p, p)}** - `{v['verdict_material']}` "
                     f"({v['material_wins']} material win(s), "
                     f"{v['material_losses']} material loss(es) of 5 horizons); "
                     f"significance only: `{v['verdict']}`")
    lines += [
        "",
        f"Across all 20 tasks the gate comparison has **{n_win} material wins "
        f"and {n_loss} material losses** ({dir_txt}).",
        "",
        "The rule is pre-registered in DEC-066: per parameter the channels "
        "enter training only on `keep_image_input`, are forbidden by "
        "`reject_image_input`, and are not admitted by `mixed` or "
        "`no_material_effect`; the probe succeeds as a whole at two of four "
        "parameters. Nothing about the rule is chosen after seeing the numbers.",
        "",
        "## Context (never used for adoption)",
        "",
        "* `fusion7 against tabular` - "
        + "; ".join(f"**{LABEL.get(p, p)}** `{v['verdict_material']}`"
                    for p, v in vs_tab["per_param"].items()) + ".",
        "* `fusion2 against tabular` (the row-set control: stage 34's "
        "comparison repeated on the joint-frame rows) - "
        + "; ".join(f"**{LABEL.get(p, p)}** `{v['verdict_material']}`"
                    for p, v in f2_tab["per_param"].items()) + ".",
        "",
        "The row-set control matters because these rows are a subset of stage "
        "34's (a timestamp needs all seven channels): if `fusion2 against "
        "tabular` moved materially here, the restriction itself would be doing "
        "work and the gate would need that read first.",
        "",
        "## Reading the significance column",
        "",
        f"On {n_test:,} test rows a paired bootstrap resolves differences of a "
        f"few ten-thousandths of an MAE, so `significant` is not the same as "
        f"`material`. The floor is {FLOOR_PCT} % of the base-arm MAE, set from "
        "measurement before kernels were pinned (re-running identical code "
        "moved effects of up to 0.24 % of MAE across the significance line), "
        "which is why the material column decides adoption and the "
        "significance-only verdicts are reported beside it rather than instead "
        "of it.",
        "",
        "Kernels run deterministically (cuDNN deterministic algorithms, "
        "`use_deterministic_algorithms(True)`) so a re-run reproduces these "
        "numbers.",
        "",
        f"Compute: {d['compute']['fits']} fits, "
        f"{d['compute']['total_train_seconds'] / 60:.1f} min of training, "
        f"device `{d['compute']['device']}`.",
        "",
        "Artefacts: `results/exp_30_aia_channels/aia_channels.csv` (one row "
        "per task x arm x seed), `results/exp_30_aia_channels/aia_channels."
        "json` (comparisons, verdicts, adoption). Pre-registration: "
        "`docs/DECISION_LOG.md` DEC-066; scope lock: DEC-065; acquisition: "
        "DEC-064.",
        "",
        "_End of report. Regenerate with `python scripts/43_aia_channels.py`._",
    ]
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
