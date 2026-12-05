"""Stage 36 - does a temporal window of AIA frames rescue the image input? (DEC-050)

Stage 34 rejected daily imagery and stage 35 rejected 6-hourly imagery: neither
beat the tabular baseline, and cadence recovered only part of the damage. Both
stages used a *single* frame per row, chosen as the latest frame at or before
`t - 1 AU / v(t)`. That instant is a point estimate of when the plasma left the
Sun, built from the speed measured *at L1*; when the observed speed differs from
the propagation speed, the estimate is wrong and the single frame can miss the
eruption entirely. This stage tests that limitation rather than describing it.

Three arms, one row set, one parameter count:

  tabular  the 64 tabular features, no imagery (the baseline);
  single   fusion, k = 1: exactly stage 35's `six_hourly` arm, so it is the
           reproduction anchor as well as the comparison arm;
  stack    fusion_stack, k = 3: the same convolutional branch applied to each of
           the three most recent frames at or before the aligned instant, with
           the 64-d embeddings averaged.

`stack` has *the same number of parameters* as `single` - the branch is shared
across frames and the embeddings are mean-pooled - so a win cannot be explained
by capacity. Being a mean, the pooling is order-invariant: this stage tests
"more temporal context", not "motion".

Comparisons, both under the pre-registered stage-18 rule with the stage-34
materiality floor of 0.5 % of the base arm's MAE:

  stack - tabular  does imagery help at all once the model can see a window?
  stack - single   does the window help, holding branch, rows and seeds fixed?

Artefacts:
  results/exp_23_aia_window/aia_window.csv
  results/exp_23_aia_window/aia_window.json
  reports/AIA_IMAGE_WINDOW.md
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
ARMS = ("tabular", "single", "stack")
ARMS_BY_KIND = {"tabular": "tabular", "single": "fusion", "stack": "fusion_stack"}
K = 3
MAX_EPOCHS = 30
PATIENCE = 5
BATCH = 512
LR = 1e-3
DRAWS = 2000
# unchanged from stages 34 and 35, and for the same reason (DEC-048): a paired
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
    net, stats = A.train_one(ARMS_BY_KIND[arm], x_tab, idx, images, y_res, tr, va,
                             seed=seed, max_epochs=MAX_EPOCHS, patience=PATIENCE,
                             batch=BATCH, lr=LR)
    pred = A.predict(ARMS_BY_KIND[arm], net, x_tab, idx, images, te, stats,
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
    """b - a on the mean-of-seeds absolute error, in the stage-34/35 shape."""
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


def _window_geometry(idx_win: np.ndarray, img_dates: np.ndarray, k: int) -> dict:
    """How wide the windows actually are, measured rather than assumed.

    The columns are consecutive frames in the corpus timeline, so their spacing is
    the archive's own. Reporting the median gap and the share of windows wider
    than the nominal cadence says whether "three frames" means eighteen hours.
    """
    ok = idx_win[:, 0] >= 0
    base = idx_win[ok]
    oldest = img_dates[base[:, -1]]
    newest = img_dates[base[:, 0]]
    span_h = (newest - oldest).astype("timedelta64[m]").astype(float) / 60.0
    steps = []
    for j in range(1, k):
        d = (img_dates[base[:, j - 1]] - img_dates[base[:, j]])
        steps.append(d.astype("timedelta64[m]").astype(float) / 60.0)
    step_h = float(np.median(np.concatenate(steps))) if steps else 0.0
    return {
        "k": k,
        "median_step_hours": round(step_h, 2),
        "median_span_hours": round(float(np.median(span_h)), 2),
        "p95_span_hours": round(float(np.percentile(span_h, 95)), 2),
        "max_span_hours": round(float(span_h.max()), 2),
        # nominal = k-1 steps at the corpus cadence; wider means a gap was crossed
        "share_wider_than_nominal": round(float(np.mean(span_h > (k - 1) * step_h * 1.5)), 4),
        "n_clamped": int((base[:, -1] == 0).sum()),
        "n_rows": int(len(base)),
    }


def main() -> int:
    P = paths()
    ddir = P["processed"] / "v2"
    daily = P["processed"] / "aia_images_64.npz"
    six = P["processed"] / "aia_images_6h_64.npz"
    out = P["results"] / "exp_23_aia_window"
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 36 - AIA temporal window ablation: single frame vs 3 frames "
          "(DEC-050)", flush=True)
    print("=" * 70, flush=True)

    for cache, roots, name in (
        (daily, {193: Path(P["aia_193"]), 211: Path(P["aia_211"])}, "daily"),
        (six, {193: Path(P["aia_193_6h"]), 211: Path(P["aia_211_6h"])}, "6-hourly"),
    ):
        if not cache.exists():
            print(f"[36] {name} cache missing; building it from {list(roots.values())}",
                  flush=True)
            made = A.build_cache(roots, cache)
            print(f"[36] built {made['n_frames']} frames, cadence "
                  f"{made['cadence_hours']} h, {made['first']} -> {made['last']}, "
                  f"{made['shape']}, {made['bytes'] / 1e6:.1f} MB", flush=True)

    man = json.loads((ddir / "manifest_core.json").read_text(encoding="utf-8"))
    cols = list(man["feature_cols"])

    d_dates, d_images = A.load_cache(daily)
    s_dates, s_images = A.load_cache(six)
    print(f"[36] 6-hourly cache : {len(s_dates)} frames {s_dates[0]} -> {s_dates[-1]}",
          flush=True)

    splits: dict[str, dict] = {}
    for name in ("train", "val", "test"):
        df = pd.read_parquet(ddir / f"ds_core_{name}.parquet")
        speed = df["flow_speed_kms"].to_numpy()
        idx_d = A.causal_image_index(df["timestamp_utc"], speed, d_dates)
        idx_s = A.causal_image_index(df["timestamp_utc"], speed, s_dates)
        idx_w = A.causal_window_index(df["timestamp_utc"], speed, s_dates, K)
        splits[name] = {"df": df, "idx_daily": idx_d, "idx_six": idx_s, "idx_win": idx_w}
        print(f"[36] {name}: {len(df):,} rows, daily {float((idx_d >= 0).mean()):.4f}, "
              f"6-hourly {float((idx_s >= 0).mean()):.4f}, "
              f"window {float((idx_w[:, 0] >= 0).mean()):.4f}", flush=True)

    # identical row set to stages 34 and 35: a frame must exist in both caches,
    # which keeps the `single` arm a like-for-like reproduction of stage 35
    keep = {k: np.flatnonzero((v["idx_daily"] >= 0) & (v["idx_six"] >= 0))
            for k, v in splits.items()}
    n_kept = {k: int(len(v)) for k, v in keep.items()}
    n_dropped = {k: int(len(splits[k]["df"]) - len(keep[k])) for k in splits}
    print(f"[36] rows kept: {n_kept} (dropped {n_dropped})", flush=True)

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
    idx_s = np.concatenate([splits[k]["idx_six"] for k in ("train", "val", "test")])
    idx_w = np.concatenate([splits[k]["idx_win"] for k in ("train", "val", "test")])

    # The z-score must come from the frames the *single-frame* arm uses, not from
    # the window's superset: over the window's frames the transform is slightly
    # different, and `single` then stops reproducing stage 35's `six_hourly` arm.
    # Measured on a first build of this stage that standardised over the window's
    # frames, the two arms disagreed by up to 6.5 % of MAE (Vsw +24 h), which
    # would have made the cross-check in the report meaningless. Both arms share
    # this one transform, so `stack - single` stays a window comparison.
    _standardise_inplace(s_images, np.unique(idx_s[tr]))
    geom = _window_geometry(idx_w[tr], s_dates, K)
    print(f"[36] window: k={geom['k']}, median step {geom['median_step_hours']} h, "
          f"median span {geom['median_span_hours']} h, p95 {geom['p95_span_hours']} h, "
          f"{geom['share_wider_than_nominal']:.1%} wider than nominal, "
          f"{geom['n_clamped']:,} clamped", flush=True)
    print(f"[36] tabular {x_tab.shape}, images {s_images.shape}", flush=True)

    rows: list[dict] = []
    for_vs_tab: dict[str, dict] = {}
    for_vs_single: dict[str, dict] = {}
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
                    idx = idx_w if arm == "stack" else idx_s
                    r = _fit_arm(arm, x_tab, y_res, cur, idx, tr, va, te,
                                 s_images, seed)
                    res[arm].append(r)
                    rows.append({"task": task, "param": param, "horizon_h": h,
                                 **{k: v for k, v in r.items() if k != "err"}})
                    print(f"[36] {task:<24} {arm:<8} seed {seed} "
                          f"MAE {r['test_MAE']:.4f} R2 {r['test_R2']:+.4f} "
                          f"({r['epochs']} ep, {r['train_seconds']:.0f}s)", flush=True)

            c_tab = _comparison(res, "tabular", "stack", param, h)
            c_sin = _comparison(res, "single", "stack", param, h)
            for_vs_tab[task] = dict(c_tab)
            for_vs_single[task] = dict(c_sin)
            per_task[task] = {
                "param": param, "horizon_h": h, "n_test": int(len(te)),
                "mae_tabular": float(np.mean([r["test_MAE"] for r in res["tabular"]])),
                "mae_single": float(np.mean([r["test_MAE"] for r in res["single"]])),
                "mae_stack": float(np.mean([r["test_MAE"] for r in res["stack"]])),
                "r2_tabular": float(np.mean([r["test_R2"] for r in res["tabular"]])),
                "r2_single": float(np.mean([r["test_R2"] for r in res["single"]])),
                "r2_stack": float(np.mean([r["test_R2"] for r in res["stack"]])),
                "stack_vs_tabular": {k: c_tab[k] for k in
                                     ("delta_mae", "ci95", "significant", "favours")},
                "stack_vs_single": {k: c_sin[k] for k in
                                    ("delta_mae", "ci95", "significant", "favours")},
                "epochs": {a: float(np.mean([r["epochs"] for r in res[a]]))
                           for a in ARMS},
            }
            pt = per_task[task]
            print(f"[36] {task:<24} tab {pt['mae_tabular']:.4f} | single "
                  f"{pt['mae_single']:.4f} | stack {pt['mae_stack']:.4f} || "
                  f"stack-tab {c_tab['delta_mae']:+.4f} ({c_tab['favours']}) | "
                  f"stack-single {c_sin['delta_mae']:+.4f} ({c_sin['favours']})",
                  flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(out / "aia_window.csv", index=False)

    # Stage 35 is the direct predecessor: its `six_hourly` arm is this stage's
    # `single` arm, same rows, same seeds, same code path. Measuring the agreement
    # is what makes `stack - single` a window comparison rather than a re-run.
    repro: dict = {"available": False}
    prev = P["results"] / "exp_22_aia_cadence" / "aia_cadence.csv"
    if prev.exists():
        old = pd.read_csv(prev)
        old = old[old["arm"] == "six_hourly"][["task", "seed", "test_MAE"]]
        cur_t = table[table["arm"] == "single"][["task", "seed", "test_MAE"]]
        merged = cur_t.merge(old, on=["task", "seed"], suffixes=("_now", "_stage35"))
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
            print(f"[36] single arm vs stage-35 six_hourly arm: {len(merged)} matched "
                  f"fits, max |dMAE| {repro['max_abs_delta_mae']:.2e}", flush=True)

    cmp_tab = A.classify(for_vs_tab, FLOOR_PCT, better="stack", base="tabular")
    cmp_sin = A.classify(for_vs_single, FLOOR_PCT, better="stack", base="single")
    mt_tab, mt_sin = cmp_tab["materiality"], cmp_sin["materiality"]
    print(f"[36] stack vs tabular: {mt_tab['n_wins']} material win(s), "
          f"{mt_tab['n_losses']} material loss(es)", flush=True)
    print(f"[36] stack vs single : {mt_sin['n_wins']} material win(s), "
          f"{mt_sin['n_losses']} material loss(es)", flush=True)
    for tag, blk in (("tabular", cmp_tab), ("single", cmp_sin)):
        print(f"[36] vs {tag} verdicts: " + ", ".join(
            f"{LABEL.get(p, p)} {v['verdict_material']} "
            f"({v['material_wins']}w/{v['material_losses']}l)"
            for p, v in _verdicts(blk).items()), flush=True)

    doc = {
        "stage": 36,
        "decision": "DEC-050",
        "design": {"k": K, "seeds": list(SEEDS), "max_epochs": MAX_EPOCHS,
                   "patience": PATIENCE, "batch": BATCH, "lr": LR,
                   "floor_pct": FLOOR_PCT,
                   "conv_params": _conv_params(),
                   "arms": list(ARMS),
                   "row_rule": "daily frame and 6-hourly frame both present"},
        "window": geom,
        "caches": {
            "daily": {"frames": int(len(d_dates)), "first": str(d_dates[0]),
                      "last": str(d_dates[-1])},
            "six_hourly": {"frames": int(len(s_dates)), "first": str(s_dates[0]),
                           "last": str(s_dates[-1])},
        },
        "rows": {"kept": n_kept, "dropped": n_dropped},
        "reproduction": repro,
        "tasks": per_task,
        "stack_vs_tabular": cmp_tab,
        "stack_vs_single": cmp_sin,
        "compute": {
            "device": table["device"].iloc[0],
            "fits": int(len(table)),
            "total_train_seconds": float(table["train_seconds"].sum()),
            "median_epochs": {a: float(table[table["arm"] == a]["epochs"].median())
                              for a in ARMS},
        },
    }
    A.write_json(out / "aia_window.json", doc)
    _write_report(doc, P["reports"] / "AIA_IMAGE_WINDOW.md")
    print(f"[36] wrote {out / 'aia_window.json'}", flush=True)
    print(f"[36] wrote {P['reports'] / 'AIA_IMAGE_WINDOW.md'}", flush=True)
    print("STAGE 36 OK", flush=True)
    return 0


def _conv_params() -> int:
    """Parameter count of the shared convolutional branch, measured from the model."""
    torch = A._torch()
    net = A.make_model("fusion", 64, torch)
    return int(sum(p.numel() for p in net.img.parameters()))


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
    """Per-parameter verdicts under either key stage 35 ('verdicts') or stage 36
    ('per_param', which is what `aia_image.classify` returns) writes."""
    return block.get("verdicts") or block.get("per_param") or {}


def _write_report(d: dict, md: Path) -> None:
    tasks = list(d["tasks"].values())
    n_tasks = len(tasks)
    n_test = tasks[0]["n_test"]
    n_h = n_tasks // len(_verdicts(d["stack_vs_tabular"]))
    cmp_tab, cmp_sin = d["stack_vs_tabular"], d["stack_vs_single"]
    mt_tab, mt_sin = cmp_tab["materiality"], cmp_sin["materiality"]
    geom = d["window"]
    repro = d["reproduction"]
    gaps_tab = sorted(t["stack_vs_tabular"]["delta_mae"] for t in tasks)
    gaps_sin = sorted(t["stack_vs_single"]["delta_mae"] for t in tasks)
    med_tab = gaps_tab[len(gaps_tab) // 2]
    med_sin = gaps_sin[len(gaps_sin) // 2]

    kept_sin = _names(cmp_sin, "verdict_material", "keep_image_input")
    kept_tab = _names(cmp_tab, "verdict_material", "keep_image_input")
    rej_tab = _names(cmp_tab, "verdict_material", "reject_image_input")
    rej_sin = _names(cmp_sin, "verdict_material", "reject_image_input")
    if mt_tab["n_wins"] == 0 and mt_sin["n_wins"] == 0:
        if mt_tab["n_losses"] or mt_sin["n_losses"]:
            headline = (
                "So both readings are negative. A window of frames does not beat the "
                "tabular baseline, and it does not beat the single frame either: the "
                "misalignment hypothesis that stages 34 and 35 left open is tested "
                "here and does not hold. The parameters whose material effects exist "
                f"at all are {rej_tab or rej_sin or 'none'}, and they are losses "
                "rather than wins."
            )
        else:
            headline = (
                "So both readings are flat: no task moves by a material amount in "
                "either comparison, so a window of frames changes nothing the "
                "tabular baseline does not already do, and the misalignment "
                "hypothesis that stages 34 and 35 left open is tested here and does "
                "not hold."
            )
    elif kept_sin:
        headline = (
            "So the window carries the image input part of the way: with the "
            "branch, the rows and the seeds held fixed, the "
            f"{geom['k']}-frame stack "
            f"beats the single frame on {mt_sin['n_wins']} of {n_tasks} tasks by a "
            f"material amount and loses {mt_sin['n_losses']}, which keeps "
            f"{kept_sin}. Against the tabular baseline the same arm wins "
            f"{mt_tab['n_wins']} and loses {mt_tab['n_losses']}."
        )
    elif mt_sin["n_wins"] > 0:
        headline = (
            "So the window removes part of the damage without repairing it: with "
            "the branch and the rows held fixed, the "
            f"{geom['k']}-frame stack improves "
            f"{mt_sin['n_wins']} of {n_tasks} tasks by a material amount against the "
            f"single frame and loses {mt_sin['n_losses']}, but no parameter reaches "
            "the two-win threshold, so nothing is kept. Against the tabular "
            f"baseline the same arm still wins {mt_tab['n_wins']} and loses "
            f"{mt_tab['n_losses']}."
        )
    else:
        headline = (
            "So the window is material only against the tabular baseline, never "
            "against the single frame: with the branch and the rows held fixed it "
            f"moves {mt_sin['n_wins']} tasks by a material amount and loses "
            f"{mt_sin['n_losses']}, so which frames the encoder sees is not what "
            f"was missing. Against tabular it wins {mt_tab['n_wins']} and loses "
            f"{mt_tab['n_losses']}."
        )

    if kept_tab or kept_sin:
        establishes = (
            "It establishes that **the image input can be made to work for some "
            "tasks when the model is allowed temporal context**: the "
            f"pre-registered rule keeps imagery for {kept_tab or 'no parameter'} "
            "against tabular"
            + (f" and for {kept_sin} against the single frame" if kept_sin else "")
            + "."
        )
    elif mt_sin["n_wins"] > 0:
        establishes = (
            "It establishes that **temporal context recovers some of the damage "
            "and nothing more**: the window is material on "
            f"{mt_sin['n_wins']} of {n_tasks} tasks when the branch is held fixed, "
            f"with {mt_sin['n_losses']} material losses, but the wins do not "
            "cluster on a parameter, so the two-win threshold is not reached and "
            "the image input remains rejected against the tabular baseline."
        )
    elif mt_tab["n_wins"] > 0:
        establishes = (
            "It establishes that **the window is material against the tabular "
            "baseline but not against the single frame**: against tabular it wins "
            f"{mt_tab['n_wins']} of {n_tasks} tasks and loses {mt_tab['n_losses']}, "
            "while with the branch and the rows held fixed it moves "
            f"{mt_sin['n_wins']} tasks by a material amount and loses "
            f"{mt_sin['n_losses']}. The gain therefore comes from imagery being "
            "present at all, not from how many frames the encoder sees, and the "
            "pre-registered rule still keeps nothing."
        )
    else:
        establishes = (
            "It establishes that **the launch-time estimate is not the binding "
            "constraint**: giving the encoder "
            f"{geom['k']} frames instead of one changes "
            f"nothing material on any of the {n_tasks} tasks, so the image input "
            "stays rejected for a reason that is not the alignment instant. The "
            "remaining candidate reasons are the encoder's resolution and the "
            "branch's capacity, and the next stage can test one of them without "
            "re-treading this one."
        )

    def _summary(mt: dict) -> str:
        bit = (f"; largest loss {mt['max_loss_pct']:+.2f} % of MAE"
               if mt["n_losses"] else "")
        return (f"Across all {n_tasks} tasks: **{mt['n_wins']} material wins, "
                f"{mt['n_losses']} material losses**{bit}.")

    lines = [
        f"# AIA temporal window: one frame vs {geom['k']} (DEC-050)",
        "",
        "Stages 34 and 35 rejected AIA imagery as a direct model input at daily and "
        "at 6-hourly cadence. Both used a single frame per row, chosen as the latest "
        "frame at or before `t - 1 AU/v(t)`. That instant is a point estimate of "
        "when the plasma left the Sun, computed from the speed measured *at L1*; "
        "when the observed speed differs from the propagation speed the estimate is "
        "wrong, and the single frame can miss the eruption. This stage tests that "
        "limitation instead of describing it.",
        "",
        "## Design",
        "",
        "Three arms on one row set:",
        "",
        "* `tabular` - the 64 tabular features, no imagery;",
        "* `single` - fusion, k = 1: the same arm as stage 35's `six_hourly`, so it "
        "is the reproduction anchor as well as the comparison arm;",
        f"* `stack` - `fusion_stack`, k = {geom['k']}: the same convolutional branch "
        f"applied to each of the {geom['k']} most recent frames at or before the "
        "aligned instant, with the 64-d embeddings averaged.",
        "",
        "The stack has **the same number of parameters** as the single-frame arm "
        f"({d['design']['conv_params']:,} in the branch), because the branch is "
        "shared across frames and the embeddings are mean-pooled. A win therefore "
        "cannot be explained by capacity. Being a mean, the pooling is "
        "order-invariant: this stage tests *more temporal context*, not *motion* - "
        "an ordered temporal encoder would change the parameter count and confound "
        "the comparison.",
        "",
        f"Rows, features, head, optimiser, seeds, the {d['design']['max_epochs']}-epoch "
        f"budget, the early-stopping rule (validation MAE, patience "
        f"{d['design']['patience']}) and the residual target `y - current value` are "
        "identical across arms. A row is kept only if a frame exists in both caches "
        f"({d['rows']['kept']['train']:,} train / {d['rows']['kept']['val']:,} val / "
        f"{d['rows']['kept']['test']:,} test), which is exactly the row set of "
        "stages 34 and 35.",
        "",
        "The window columns are consecutive frames in the corpus timeline, so their "
        "spacing is the archive's own rather than a fixed 6 h offset: a gap widens "
        "the window instead of repeating a frame. Measured on the training rows, "
        f"the median step is {geom['median_step_hours']:.2f} h, the median span "
        f"{geom['median_span_hours']:.2f} h, the 95th percentile "
        f"{geom['p95_span_hours']:.2f} h and the maximum "
        f"{geom['max_span_hours']:.2f} h; {geom['share_wider_than_nominal']:.2%} of "
        "windows are wider than one and a half nominal steps, and "
        f"{geom['n_clamped']:,} rows sit so close to the start of the corpus that "
        "their window repeats the first frame. Nothing after the aligned instant is "
        "ever included, so the rule stays causal for the same reason stage 34's is.",
        "",
        "## The two comparisons",
        "",
        f"**Stack against tabular** ({mt_tab['floor_pct']} % floor) asks whether "
        "imagery helps at all once the model can see a window. "
        f"**Stack against single** ({mt_sin['floor_pct']} % floor) asks whether the "
        "window is what was missing, holding branch, rows and seeds fixed.",
        "",
        "## Result",
        "",
        f"**Against the tabular baseline:** {mt_tab['n_wins']} of {n_tasks} tasks "
        f"improve by a material amount and {mt_tab['n_losses']} degrade materially, "
        f"where material means |delta MAE| >= {mt_tab['floor_pct']} % of the base "
        f"arm's MAE. On MAE itself, "
        f"{_direction(med_tab, 'the stack arm', 'tabular')}.",
        "",
        f"**Against the single frame:** {mt_sin['n_wins']} of {n_tasks} tasks "
        f"improve materially and {mt_sin['n_losses']} degrade; "
        f"{_direction(med_sin, 'the stack arm', 'the single-frame arm')}.",
        "",
        "| Task | MAE tabular | MAE single | MAE stack | stack - tabular "
        "| stack - single | Material vs tabular | Material vs single |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in sorted(tasks, key=lambda v: (v["param"], v["horizon_h"])):
        name = f"{_esc(LABEL.get(t['param'], t['param']))} +{t['horizon_h']} h"
        lines.append(
            f"| {name} | {t['mae_tabular']:.4f} | {t['mae_single']:.4f} "
            f"| {t['mae_stack']:.4f} | {t['stack_vs_tabular']['delta_mae']:+.4f} "
            f"| {t['stack_vs_single']['delta_mae']:+.4f} "
            f"| {t['stack_vs_tabular']['favours']} "
            f"| {t['stack_vs_single']['favours']} |")

    lines += [
        "",
        "## Verdict",
        "",
        "The verdict names below are the pre-registered stage-18 labels, kept "
        "verbatim from stages 34 and 35 so the stages stay comparable. Under the "
        "second heading they refer to the **number of frames**, not to imagery as "
        "such: `keep_image_input` there means the window is materially better than "
        "the single frame.",
        "",
        "**Imagery with a window, against the tabular baseline** (material reading, "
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
        "**The window, with the branch held fixed** (stack minus single):",
        "",
    ]
    for p, v in _verdicts(cmp_sin).items():
        lines.append(f"* **{LABEL.get(p, p)}** - `{v['verdict_material']}` "
                     f"({v['material_wins']} material win(s), "
                     f"{v['material_losses']} material loss(es) of {n_h} horizons)")
    lines += [
        "",
        _summary(mt_sin),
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
        "1. **Resolution.** Frames are 64x64 block means of 1024x1024 images, which "
        "discard active-region loops, sigmoids and filament detail.",
        "2. **Order.** The window is mean-pooled, so the model sees *which* frames "
        "were there but not *in what order* the corona changed. A temporal encoder "
        "would test motion rather than context.",
        "3. **Association.** The window is centred on a point estimate derived from "
        "the L1 speed; a CME that arrives at a very different speed from the one "
        "predicted by the transit-time model is still mis-centred, and "
        f"{geom['k']} frames at a {geom['median_step_hours']:.1f} h median step "
        f"cover only {geom['median_span_hours']:.1f} h of a transit that can be "
        "uncertain by days.",
        "",
        "## Reproduction",
        "",
        "Kernels run deterministically (`cudnn.deterministic`, "
        "`use_deterministic_algorithms(True, warn_only=True)`), as in stages 34 and "
        "35. The caches are rebuilt from the raw FITS files when absent and are not "
        "committed.",
        "",
        (f"The cross-check from the other side is the same claim: the `single` arm "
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
