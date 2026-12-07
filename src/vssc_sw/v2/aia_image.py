"""SDO/AIA images as a direct model input (DEC-048).

The project's earlier AIA work used **summary statistics** per image (mean, std,
percentiles, a 4x4 grid). This module takes the image itself: both wavelengths
are block-averaged 1024x1024 -> 64x64, log1p-scaled, and fed to a small
convolutional branch that is fused with the 64 tabular solar-wind features.

Two things are deliberately identical between the arms that are compared:

  * the tabular branch, the head, the seeds, the epoch budget and the early
    stopping rule (validation MAE, patience 5);
  * the rows: the image for a row is the **latest image at or before t - tau**,
    with tau = 1 AU / v(t) the propagation delay, exactly as `v2.aia.align_aia`
    does it. No image from the future can enter a row, and rows older than the
    7-day tolerance are marked missing rather than filled forward.

So the only difference between the two arms is whether the convolutional branch
exists, which is what makes the comparison an ablation rather than a claim.

The cache is keyed by **timestamp**, not by day (DEC-049): the daily corpus
yields one frame per day at 00:00 UTC and the 6-hourly corpus yields four, and
both go through the same alignment rule, so a cadence experiment changes the
frame that is selected and nothing else.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

AU_KM = 149597870.7
PIXELS = 64
TOLERANCE_DAYS = 7.0
CHANNELS = (193, 211)
# Every kind `make_model` implements, and the single source of truth for both
# the builder's own validation and `IMAGE_KINDS`. Deriving the image set from
# this tuple is what makes the failure mode structurally impossible: adding a
# kind here feeds it imagery, and passing a kind that is not here raises before
# a single fit is spent rather than training a model that silently reads no
# pixels (stage 41).
MODEL_KINDS = ("tabular", "fusion", "fusion_stack", "fusion128", "fusion_wide")
# model kinds whose forward pass consumes imagery; `fusion_stack` takes a window,
# `fusion128` a 128x128 frame through the stride-4 branch, and `fusion_wide` a
# single 64x64 frame through a branch three times wider than `fusion`'s
IMAGE_KINDS = tuple(k for k in MODEL_KINDS if k != "tabular")


# ------------------------------------------------------------------ pixels
def _discover(aia_roots: dict[int, Path]) -> dict[tuple[np.datetime64, int], str]:
    """(timestamp, channel) -> file path, for every AIA frame on disk.

    The timestamp comes from the file name (``AIA<yyyymmdd>_<HHMM>_<ch>.fits``),
    so the same function serves the daily corpus (one ``0000`` frame per day) and
    the 6-hourly corpus (``0000``/``0600``/``1200``/``1800``). Resolution is one
    minute, which is finer than any cadence the project holds (DEC-049).
    """
    out: dict[tuple[np.datetime64, int], str] = {}
    for ch, root in aia_roots.items():
        for p in Path(root).rglob("*.fits"):
            name = p.name
            # AIA<yyyymmdd>_<HHMM>_<ch>.fits
            if not name.startswith("AIA") or len(name) < 19:
                continue
            day, hhmm = name[3:11], name[12:16]
            if name[-9:-5] != f"{ch:04d}" or len(hhmm) != 4 or not hhmm.isdigit():
                continue
            out[(np.datetime64(f"{day[:4]}-{day[4:6]}-{day[6:8]}"
                               f"T{hhmm[:2]}:{hhmm[2:]}", "m"), ch)] = str(p)
    return out


def _read_one(path: str, pixels: int = PIXELS) -> np.ndarray:
    """One FITS frame -> `pixels` x `pixels` float32 block means (NaN-free)."""
    import warnings

    from astropy.io import fits

    warnings.filterwarnings("ignore")
    with fits.open(path, memmap=False) as hdul:
        arr = np.asarray(hdul[1].data, dtype=np.float32)
    k = arr.shape[0] // pixels
    small = arr.reshape(pixels, k, pixels, k).mean(axis=(1, 3))
    return np.nan_to_num(small, nan=0.0, posinf=0.0, neginf=0.0)


def _read_frame(job: tuple[np.datetime64, list[str], int]
                ) -> tuple[np.datetime64, np.ndarray] | None:
    stamp, paths, pixels = job
    try:
        planes = [_read_one(p, pixels) for p in paths]
    except Exception:
        return None
    return stamp, np.stack(planes)


def build_cache(aia_roots: dict[int, Path], out_path: Path,
                workers: int | None = None, pixels: int = PIXELS,
                channels: tuple[int, ...] = CHANNELS) -> dict:
    """Write every timestamp holding **all** `channels` to one .npz.

    `channels` is the stack order and the completeness gate together: a
    timestamp enters the cache only when every requested channel has a readable
    frame, and plane `i` of the stored stack is channel `channels[i]`. The
    default `(193, 211)` is exactly the behaviour stages 34 to 42 were
    validated under; stage 43 passes the seven-channel tuple of DEC-066 and
    reads the order back from the file's own `channels` key.

    Grouping is by timestamp, not by day, so the identical code builds the daily
    corpus (one frame per day) and the 6-hourly corpus (four frames per day) and
    the two caches share one alignment path. `pixels` sets only the block size of
    the stored frames - 64 by default, 128 for the resolution ablation of stage
    37 - and two resolutions never overwrite each other because the caller gives
    them different file names (`aia_images_6h_64.npz` / `aia_images_6h_128.npz`).
    The frame *set* depends on the roots alone, so both caches cover exactly the
    same timestamps and one alignment path serves both.
    """
    found = _discover(aia_roots)
    stamps = sorted({t for (t, ch) in found
                     if all((t, c) in found for c in channels)})
    jobs = [(t, [found[(t, c)] for c in channels], pixels) for t in stamps]

    frames: list[np.ndarray] = []
    kept: list[np.datetime64] = []
    workers = workers or max((os.cpu_count() or 4) // 2, 1)
    total = len(jobs)
    step = max(total // 10, 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for n, res in enumerate(ex.map(_read_frame, jobs, chunksize=8), 1):
            if res is None:
                continue
            stamp, stack = res
            kept.append(stamp)
            frames.append(stack.astype(np.float16))
            if total >= 500 and n % step == 0:
                print(f"[cache] {n:,}/{total:,} frames read", flush=True)

    arr = (np.stack(frames) if frames
           else np.zeros((0, len(channels), pixels, pixels), dtype=np.float16))
    dates = np.array(kept, dtype="datetime64[m]")
    np.savez_compressed(out_path, dates=dates, pixels=arr,
                        channels=np.asarray(channels, dtype=np.int64))
    cadence_min = (float(np.median(np.diff(dates).astype("timedelta64[m]").astype(int))) / 60.0
                   if len(dates) > 1 else 0.0)
    # log1p keeps the dynamic range of the corona usable for standardisation
    return {
        "n_frames": len(kept),
        "n_days": len({str(t)[:10] for t in kept}),
        "cadence_hours": round(cadence_min, 2),
        "first": str(kept[0]) if kept else None,
        "last": str(kept[-1]) if kept else None,
        "shape": list(arr.shape),
        "channels": list(channels),
        "path": str(out_path),
        "bytes": out_path.stat().st_size if out_path.exists() else 0,
    }


def load_cache(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """timestamps (datetime64[m]) and pixels (n, 2, P, P) float32 in log1p space.

    `P` is the cache's own resolution - 64 for the caches stages 34 to 36 used,
    128 for the resolution ablation of stage 37. The transform is done in place
    on the float32 copy: at 128 px the array is ~3 GB, and the three temporaries
    the obvious expression builds would triple that peak for no difference in the
    result (same `maximum`, same `log1p`, same dtype, element for element).
    """
    with np.load(path) as z:
        dates = z["dates"].astype("datetime64[m]")
        px = z["pixels"].astype(np.float32)
    np.maximum(px, 0.0, out=px)
    np.log1p(px, out=px)
    return dates, px


# ------------------------------------------------------------------ alignment
def causal_image_index(ts: pd.Series, speed: np.ndarray, img_dates: np.ndarray,
                       tolerance_days: float = TOLERANCE_DAYS) -> np.ndarray:
    """Row -> image index using exactly the rule of `v2.aia.align_aia`.

    The image used for a row at time t is the latest frame at or before
    ``t - 1 AU / v(t)``, with a 7-day tolerance; ``-1`` marks a row with no usable
    frame. Implemented with `merge_asof(direction="backward")` - the same code
    path the tabular AIA features use - so the two alignment routes agree.
    """
    t = pd.to_datetime(pd.Series(np.asarray(ts)))
    if t.dt.tz is None:
        t = t.dt.tz_localize("UTC")
    v = np.maximum(np.nan_to_num(np.asarray(speed, dtype=float), nan=400.0), 50.0)
    tau = pd.to_timedelta(AU_KM / v / 86400.0, unit="D")

    left = pd.DataFrame({"row": np.arange(len(v)), "img_date": (t - tau).to_numpy()})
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


def causal_window_index(ts: pd.Series, speed: np.ndarray, img_dates: np.ndarray,
                        k: int, tolerance_days: float = TOLERANCE_DAYS) -> np.ndarray:
    """Row -> the `k` most recent frames at or before the aligned instant.

    Column 0 is the frame `causal_image_index` already chooses, so a window is a
    strict superset of the single frame and `k == 1` reproduces it exactly. Older
    columns are the immediately preceding frames in the corpus timeline: the
    archive's own spacing, not a fixed 6 h offset, so a gap is a wider window
    rather than a repeated frame. A row whose aligned index is below `k - 1`
    repeats the first frame and is counted by the caller; a row with no aligned
    frame at all is `-1` in every column, which is how the row gets dropped.

    Nothing after the aligned instant is ever included, so the rule stays causal
    for the same reason `causal_image_index` is (DEC-048).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    base = causal_image_index(ts, speed, img_dates, tolerance_days)
    out = np.full((len(base), k), -1, dtype=np.int64)
    ok = base >= 0
    out[ok, 0] = base[ok]
    for j in range(1, k):
        out[ok, j] = np.maximum(base[ok] - j, 0)
    return out


# ------------------------------------------------------------------ models
def _torch():
    import torch  # noqa: F401

    return torch


def make_model(kind: str, n_tab: int, torchmod=None,
               channels: tuple[int, ...] = CHANNELS):
    """`tabular`, `fusion` / `fusion128` / `fusion_wide` (one frame) or
    `fusion_stack` (k frames).

    `channels` sets the convolution's input planes and nothing else: the
    default is the project's two-channel corpus, and a caller with a
    wider cache (stage 43, DEC-066) passes its own tuple so the branch grows
    only by `len(channels) x 16 x 25` weights in the first convolution.

    `fusion_stack` is the same convolutional branch and the same head as `fusion`;
    the branch is applied to each frame in the window and the 64-d embeddings are
    averaged. That is deliberate: it adds temporal context without adding
    parameters, so a window-vs-single comparison cannot be explained by capacity
    (stage 36, DEC-050). Being a mean, it is order-invariant - it tests "more
    context", not "motion".

    `fusion128` is the resolution arm of stage 37 (DEC-052): the same branch fed
    128x128 frames, with the first convolution at stride 4 instead of 2 so that
    128/4 = 64/2 = 32. The two arms therefore build an identical 32x32 feature
    map, every downstream layer has the same shape, and the parameter count is
    bit-for-bit the same - only the pixel scale differs, which is what makes the
    comparison a resolution ablation rather than a capacity one.

    `fusion_wide` is the capacity arm of stage 41 (DEC-060): the same two
    convolutions and the same pooling at the same strides, with 32/64 filters
    instead of 16/32 and a 128-wide embedding instead of 64. The branch grows
    from 38,288 to 151,328 parameters and the whole network from 63,121 to
    184,353 at n_tab = 64. The head keeps its exact depth and widths
    (128 -> 64 -> 1); only its first layer widens, and only because it must
    absorb the wider embedding. So the *branch* is the thing that changed, which
    is what makes `fusion_wide - fusion` a capacity measurement rather than a
    re-architecture.
    """
    torch = torchmod or _torch()
    if kind not in MODEL_KINDS:
        raise ValueError(f"unknown model kind {kind!r}; expected one of "
                         f"{MODEL_KINDS}")
    nn = torch.nn

    class Tabular(nn.Module):  # type: ignore[name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_tab, 128), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, 1),
            )

        def forward(self, x_tab, x_img):
            return self.net(x_tab).squeeze(-1)

    class Fusion(nn.Module):  # type: ignore[name-defined]
        def __init__(self, stack: bool = False, stride: int = 2,
                     wide: bool = False) -> None:
            super().__init__()
            self.stack = stack
            # 32/64/128 for `fusion_wide`, 16/32/64 otherwise. Everything else -
            # kernel sizes, strides, pooling, the head's depth and widths - is
            # shared, so the two differ in branch capacity and in nothing else.
            c1, c2, emb = (32, 64, 128) if wide else (16, 32, 64)
            self.img = nn.Sequential(
                # stride 2 on 64x64 and stride 4 on 128x128 both give 32x32, so
                # the two resolutions share every shape and every parameter
                nn.Conv2d(len(channels), c1, 5, stride=stride, padding=2), nn.ReLU(),
                nn.MaxPool2d(2),                       # 16 x 16
                nn.Conv2d(c1, c2, 3, stride=2, padding=1), nn.ReLU(),
                nn.MaxPool2d(2),                       # 4 x 4
                nn.Flatten(), nn.Linear(c2 * 4 * 4, emb), nn.ReLU(),
            )
            self.net = nn.Sequential(
                nn.Linear(n_tab + emb, 128), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, 1),
            )

        def forward(self, x_tab, x_img):
            if self.stack:
                b, k = x_img.shape[0], x_img.shape[1]
                z = self.img(x_img.reshape(b * k, *x_img.shape[2:]))
                z = z.reshape(b, k, -1).mean(dim=1)
            else:
                z = self.img(x_img)
            return self.net(torch.cat([x_tab, z], dim=1)).squeeze(-1)

    if kind == "tabular":
        return Tabular()
    return Fusion(stack=(kind == "fusion_stack"),
                  stride=(4 if kind == "fusion128" else 2),
                  wide=(kind == "fusion_wide"))


def _seed_everything(torch, seed: int) -> None:
    """Seed and force deterministic kernels.

    Without this the convolution backward pass picks a non-deterministic cuDNN
    algorithm, and a borderline `delta_mae` of order 1e-4 can move in or out of
    significance between two runs of the same code. DEC-048 records the check.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:                      # older torch without warn_only
        torch.use_deterministic_algorithms(True)


def train_one(kind: str, x_tab: np.ndarray, img_idx: np.ndarray,
              images: np.ndarray, y: np.ndarray,
              tr: np.ndarray, va: np.ndarray, seed: int,
              max_epochs: int = 30, patience: int = 5, batch: int = 512,
              lr: float = 1e-3,
              channels: tuple[int, ...] = CHANNELS) -> tuple[object, dict]:
    """Fit one arm on `tr`, early-stop on `va` (validation MAE).

    Returns the fitted network and the statistics needed to score new rows.
    Test rows are never passed in, so no test information can reach training.
    `channels` reaches `make_model` unchanged, so a wider image cache trains a
    wider first convolution and nothing else (DEC-066).
    """
    torch = _torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _seed_everything(torch, seed)

    mu, sd = float(x_tab[tr].mean()), float(x_tab[tr].std() or 1.0)
    ym, ys = float(y[tr].mean()), float(y[tr].std() or 1.0)

    xt = torch.from_numpy(((x_tab - mu) / sd).astype(np.float32))
    yi = torch.from_numpy(((y - ym) / ys).astype(np.float32))
    imgs_host = torch.from_numpy(images)                      # CPU, gathered per batch
    idx_all = torch.from_numpy(img_idx)

    net = make_model(kind, x_tab.shape[1], torch, channels=channels).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = torch.nn.MSELoss()

    best, bad, best_state, epochs = float("inf"), 0, None, 0
    tr_t = torch.from_numpy(tr.astype(np.int64))
    va_t = torch.from_numpy(va.astype(np.int64))

    def batch_inputs(b):
        xb = xt[b].to(device)
        ib = imgs_host[idx_all[b]].to(device) if kind in IMAGE_KINDS else None
        return xb, ib

    for epoch in range(max_epochs):
        net.train()
        perm = tr_t[torch.randperm(len(tr_t))]
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            xb, ib = batch_inputs(b)
            opt.zero_grad()
            loss = lossf(net(xb, ib), yi[b].to(device))
            loss.backward()
            opt.step()

        net.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(va_t), 4096):
                b = va_t[i:i + 4096]
                xb, ib = batch_inputs(b)
                preds.append(net(xb, ib).cpu().numpy())
        p = np.concatenate(preds) * ys + ym
        mae_va = float(np.mean(np.abs(p - y[va])))
        epochs = epoch + 1
        if mae_va < best - 1e-6:
            best, bad = mae_va, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
    return net, {"mu": mu, "sd": sd, "ym": ym, "ys": ys, "epochs": epochs,
                 "best_val_mae": best, "device": str(device)}


def predict(kind: str, net, x_tab: np.ndarray, img_idx: np.ndarray,
            images: np.ndarray, rows: np.ndarray, stats: dict,
            batch: int = 4096) -> np.ndarray:
    """Score `rows` with a fitted network; test is opened exactly once."""
    torch = _torch()
    device = next(net.parameters()).device
    xt = torch.from_numpy(((x_tab - stats["mu"]) / stats["sd"]).astype(np.float32))
    imgs_host = torch.from_numpy(images)
    idx_all = torch.from_numpy(img_idx)
    rt = torch.from_numpy(rows.astype(np.int64))
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rt), batch):
            b = rt[i:i + batch]
            xb = xt[b].to(device)
            ib = imgs_host[idx_all[b]].to(device) if kind in IMAGE_KINDS else None
            out.append(net(xb, ib).cpu().numpy())
    return np.concatenate(out) * stats["ys"] + stats["ym"]


# ------------------------------------------------------------------ metrics
def r2(y_true, y_pred) -> float:
    y = np.asarray(y_true, float)
    p = np.asarray(y_pred, float)
    ss = float(np.sum((y - p) ** 2))
    st = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss / st if st else float("nan")


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def block_bootstrap_delta(y, err_a, err_b, block: int = 24, draws: int = 2000,
                          seed: int = 42) -> dict:
    """Paired moving-block bootstrap of MAE(b) - MAE(a), in the project's style.

    Vectorised form of the estimator used elsewhere: the statistic of a draw is
    the mean of `nb` windows of length `block` drawn with replacement from the
    difference series, so the per-window sums can be precomputed once with a
    sliding window and only the draw matrix is resampled. Same estimator, ~1000x
    faster than the loop, which matters because this stage runs 20 of them.
    """
    rng = np.random.default_rng(seed)
    d = np.asarray(err_b, float) - np.asarray(err_a, float)
    n = len(d)
    block = max(1, min(block, n))
    nb = max(n // block, 1)
    windows = np.lib.stride_tricks.sliding_window_view(d, block).sum(axis=1)
    starts = rng.integers(0, len(windows), size=(draws, nb))
    means = windows[starts].sum(axis=1) / (nb * block)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"delta_mae": float(d.mean()), "ci95": [float(lo), float(hi)],
            "significant": bool(lo > 0 or hi < 0), "block_h": block,
            "draws": draws}


def _rule(wins: int, losses: int) -> str:
    """The stage-18 rule, with its two-condition tie made explicit.

    The rule names two conditions and does not order them, so 2 wins and 2
    losses satisfy both. It is reported as `mixed` rather than being decided by
    whichever branch happens to come first (DEC-048).
    """
    if wins >= 2 and losses >= 2:
        return "mixed"
    if wins >= 2:
        return "keep_image_input"
    if losses >= 2:
        return "reject_image_input"
    return "no_significant_gain"


def score_task(v: dict, floor_pct: float, better: str = "fusion",
               base: str = "tabular") -> dict:
    """Fill `pct_delta` and `material` on one task row; idempotent.

    `better`/`base` name the two arms of the comparison so the same rule can be
    applied to a comparison whose arms are not literally "fusion" and "tabular"
    (stage 35 compares 6-hourly frames against daily frames). A negative
    `pct_delta` always means the `better` arm has the lower error.
    """
    v["pct_delta"] = 100.0 * v["delta_mae"] / v["mae_tabular"]
    v["material"] = (better if v["pct_delta"] <= -floor_pct
                     else base if v["pct_delta"] >= floor_pct
                     else "neither")
    return v


def classify(per_task: dict[str, dict], floor_pct: float, *,
             better: str = "fusion", base: str = "tabular") -> dict:
    """Score every task and apply the pre-registered verdict twice.

    Fills `pct_delta` and `material` on each task dict, then aggregates per
    parameter under (a) significance alone and (b) significance plus a
    materiality floor of `floor_pct` percent of the tabular MAE. The two are
    reported separately because a paired bootstrap on >50k rows resolves
    differences far smaller than anything that matters (DEC-048).

    `better`/`base` name the two arms being compared, so stage 35 can reuse this
    for 6-hourly-vs-daily without relabelling its data. The verdict strings are
    the stage-18 rule's own names and are kept verbatim across stages so the two
    stages stay comparable; under a cadence comparison they refer to the frame
    interval rather than to imagery as such.
    """
    for _, v in per_task.items():
        score_task(v, floor_pct, better, base)
    per_param: dict[str, dict] = {}
    for param in sorted({v["param"] for v in per_task.values()}):
        tasks = [t for t, v in per_task.items() if v["param"] == param]
        wins = sum(1 for t in tasks if per_task[t]["favours"] == better)
        losses = sum(1 for t in tasks if per_task[t]["favours"] == base)
        mw = sum(1 for t in tasks if per_task[t]["material"] == better)
        ml = sum(1 for t in tasks if per_task[t]["material"] == base)
        per_param[param] = {
            "significant_wins": wins, "significant_losses": losses,
            "verdict": _rule(wins, losses),
            "material_wins": mw, "material_losses": ml,
            "verdict_material": _rule(mw, ml).replace("no_significant_gain",
                                                      "no_material_effect"),
        }

    win_tasks = sorted(t for t, v in per_task.items() if v["material"] == better)
    loss_tasks = sorted(t for t, v in per_task.items() if v["material"] == base)
    return {
        "per_param": per_param,
        "materiality": {
            "floor_pct": floor_pct,
            "n_wins": len(win_tasks), "n_losses": len(loss_tasks),
            "tasks_wins": win_tasks, "tasks_losses": loss_tasks,
            "max_win_pct": min([per_task[t]["pct_delta"] for t in win_tasks],
                               default=0.0),
            "max_loss_pct": max([per_task[t]["pct_delta"] for t in loss_tasks],
                                default=0.0),
        },
    }


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
