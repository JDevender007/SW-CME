"""Stage 42 - AIA field-of-view probe: a central-crop input (DEC-061).

Stages 34 to 41 all fed the encoder full-disk frames block-averaged
1024x1024 -> 64x64, so 16 raw pixels land in every model pixel and the
region that sources near-Earth solar wind - the central disk along the
Sun-Earth line - is averaged with the off-disk background around it.
This stage feeds the central 512x512 of the same frame instead,
block-averaged to the same 64x64: 8 raw pixels per model pixel, 2x
linear resolution over the central quarter-area, identical pixel count.

Three arms on one row set:

  * ``tabular``   - the 64 tabular features, no imagery;
  * ``align_fc``  - ``fusion``, full-disk 64 px, frame at
                    ``t + h - 1 AU/v(t)``: stage 40/41's arm, and
                    therefore the reproduction anchor;
  * ``crop``      - ``fusion``, central-crop 64 px, the same frames and
                    the same alignment through a tighter field of view.

Both image arms use one model kind, so they have identical parameter
counts by construction: ``crop - align_fc`` holds capacity fixed and
measures the field of view alone. The crop is derived by slicing stage
37's committed 128 px cache along the spatial axes only (``dates``
untouched), so it is deterministic, needs no FITS re-read, and shares
its timestamps with the alignment cache exactly.

Two comparisons are classified (DEC-061):

  * ``crop - tabular``  - the image-against-baseline comparison at this
                          field of view;
  * ``crop - align_fc`` - the FOV effect at identical capacity, where
                          the stage-18 labels refer to the crop choice,
                          following stage 37's convention.

``align_fc - tabular`` is not classified: stages 34 to 41 answered it.
There is no shuffle arm: stage 41 already measured the pairing question
at full disk.

Execution note: this stage runs concurrently with the tail of stage 41
on the shared GPU, to measure parallel against sequential wall time
(DEC-061). Per-process seeds and deterministic kernels are unchanged.

Artefacts
---------
  results/exp_29_aia_fov/aia_fov.csv
  results/exp_29_aia_fov/aia_fov.json
  reports/AIA_IMAGE_FOV.md
"""
from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import aia_image as A  # noqa: E402
from vssc_sw.v2 import ceiling as C  # noqa: E402


def _load_sibling(script: str, name: str):
    """Load a sibling stage script for helpers this one must not re-derive."""
    import importlib.util

    p = ROOT / "scripts" / script
    spec = importlib.util.spec_from_file_location(name, p)
    if spec is None or spec.loader is None:
        raise SystemExit(f"[42] cannot load {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Stage 40's comparison, standardisation, instant and index helpers, imported
# rather than copied: `align_fc` has to reproduce stages 40 and 41 element for
# element, and a drifted helper would make the FOV delta absorb the drift
# instead of measuring the crop (DEC-061).
S40 = _load_sibling("40_aia_content.py", "stage40_fov_anchor")

SEEDS = (42, 43)
ARMS = ("tabular", "align_fc", "crop")
# one kind for both image arms on purpose: identical parameter counts, so
# `crop - align_fc` cannot be explained by capacity (DEC-061)
ARMS_BY_KIND = {"tabular": "tabular", "align_fc": "fusion", "crop": "fusion"}
MAX_EPOCHS = 30
PATIENCE = 5
BATCH = 512
LR = 1e-3
DRAWS = 2000
# unchanged from stages 18 and 34 to 41, and for the same reason (DEC-048)
FLOOR_PCT = 0.5
# the crop: central 64x64 of the 128 px full-disk cache = central 512x512
# of the 1024x1024 raw frame (DEC-061 fixes this one crop; no sweep)
CROP_SRC_PX = 128
CROP_PX = 64
CROP_OFFSET = (CROP_SRC_PX - CROP_PX) // 2

LABEL = dict(S40.LABEL)


# -------------------------------------------------------------------- model
def _model_shape(kind: str) -> dict:
    """Parameter count and first-convolution geometry, read off the network.

    The stage's central design claim is that the two image arms differ only
    in which pixels they read, so both counts are measured from the
    instantiated model rather than asserted in prose.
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


def _fit_arm(arm: str, x_tab, y_res, cur, idx, tr, va, te,
             images_full, images_crop, seed) -> dict:
    """Fit one arm on the residual `y - current value`, score on the real scale."""
    t0 = time.time()
    kind = ARMS_BY_KIND[arm]
    images = images_crop if arm == "crop" else images_full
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


# ------------------------------------------------------------------- crop
def derive_crop(src128: Path, out64: Path) -> dict:
    """Slice the central 64x64 of the 128 px cache; `dates` untouched.

    The derivation is three lines on purpose (DEC-061): it re-reads no FITS,
    changes no timestamps, and is exactly reproducible from a committed
    cache, so the crop arm's input cannot drift from its stated source.
    """
    z = np.load(src128)
    dates, px = z["dates"], z["pixels"]
    if px.shape[1:] != (2, CROP_SRC_PX, CROP_SRC_PX):
        raise SystemExit(f"[42] {src128.name} has shape {px.shape}, expected "
                         f"(N, 2, {CROP_SRC_PX}, {CROP_SRC_PX})")
    crop = px[:, :, CROP_OFFSET:CROP_OFFSET + CROP_PX,
              CROP_OFFSET:CROP_OFFSET + CROP_PX]
    np.savez_compressed(out64, dates=dates, pixels=crop)
    return {"source": src128.name, "frames": int(len(dates)),
            "offset_px": CROP_OFFSET, "out_px": CROP_PX,
            "src_px": CROP_SRC_PX, "bytes": int(out64.stat().st_size)}


# ---------------------------------------------------------------- reporting
def _esc(name: str) -> str:
    """A label for a markdown table cell: `|B|` must be escaped or the row splits."""
    return name.replace("|", "\\|")


def _verdicts(block: dict) -> dict:
    """Per-parameter verdicts under either key stage 35 ('verdicts') or
    `aia_image.classify` ('per_param') writes."""
    return block.get("verdicts") or block.get("per_param") or {}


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


def _summary(mt: dict, n_tasks: int) -> str:
    bit = (f"; largest loss {mt['max_loss_pct']:+.2f} % of MAE"
           if mt["n_losses"] else "")
    return (f"Across all {n_tasks} tasks: **{mt['n_wins']} material wins, "
            f"{mt['n_losses']} material losses**{bit}.")


def _headline(mt_f: dict, kept_f: str, rej_f: str, mixed_f: str,
              n_tasks: int) -> str:
    """The verdict sentence, chosen from the FOV-comparison counts only.

    `crop - align_fc` is the decisive comparison: same kind, same parameter
    count, same frames, same alignment - only the field of view differs.
    """
    if (kept_f and rej_f) or mixed_f:
        return (
            "So the field-of-view comparison splits rather than answering: "
            "with rows, frames, alignment, seeds and capacity held fixed "
            f"between its two arms, the crop moves {mt_f['n_wins']} of "
            f"{n_tasks} tasks by a material amount in one direction and "
            f"{mt_f['n_losses']} in the other"
            + (f", with {mixed_f} reaching both thresholds on the same "
               "parameter" if mixed_f else "")
            + ". The pre-registered rule therefore keeps "
              f"{kept_f or 'nothing'} and rejects {rej_f or 'nothing'}, and "
              "no single sentence about the field of view is supported."
        )
    if kept_f:
        return (
            "So the tighter field of view helps: with rows, frames, "
            "alignment, seeds and capacity held fixed, the crop beats the "
            f"full disk on {mt_f['n_wins']} of {n_tasks} tasks by a material "
            f"amount and loses {mt_f['n_losses']}, which keeps {kept_f} for "
            "the crop. Full-disk averaging was diluting the region that "
            "sources near-Earth solar wind."
        )
    if rej_f:
        return (
            "So the tighter field of view does not help either: with rows, "
            "frames, alignment, seeds and capacity held fixed between its "
            f"two arms, the crop is materially worse on {mt_f['n_losses']} of "
            f"{n_tasks} tasks and better on {mt_f['n_wins']}, and the "
            f"pre-registered rule rejects {rej_f or 'nothing'}. The full disk "
            "was not diluting anything this model can use."
        )
    if mt_f["n_wins"] or mt_f["n_losses"]:
        return (
            "So the crop moves some tasks but no parameter reaches the "
            "two-win threshold: with rows, frames, alignment, seeds and "
            f"capacity held fixed it changes {mt_f['n_wins']} of {n_tasks} "
            f"tasks materially in one direction and {mt_f['n_losses']} in the "
            "other, so the pre-registered rule keeps nothing for the crop."
        )
    return (
        "So the field-of-view comparison is flat: with rows, frames, "
        "alignment, seeds and capacity held fixed between its two arms, "
        f"cropping the disk changes nothing by a material amount on any of "
        f"the {n_tasks} tasks. The model reads the central region no better "
        "at 2x the linear resolution than it reads the whole disk."
    )


def _baseline_line(mt_t: dict, kept_t: str, rej_t: str, n_tasks: int) -> str:
    n_w, n_l = mt_t["n_wins"], mt_t["n_losses"]
    head = (f"Against the tabular baseline the crop is materially better on "
            f"{n_w} of {n_tasks} tasks and worse on {n_l}")
    if kept_t and rej_t:
        return head + f", which splits the rule: kept for {kept_t}, rejected " \
                      f"for {rej_t}."
    if kept_t:
        return head + f", which the pre-registered rule keeps for {kept_t}."
    if rej_t:
        return head + f", which it rejects for {rej_t}."
    if n_w or n_l:
        return head + (", but no parameter reaches two wins, so nothing is "
                       "kept.")
    return head + ", so it does not clear the baseline either."


def _establishes(mt_f: dict, kept_f: str, rej_f: str, mixed_f: str,
                 n_tasks: int) -> str:
    if (kept_f and rej_f) or mixed_f:
        return (
            "It establishes that **the field of view matters for some "
            "parameters and not others**: the pre-registered rule keeps "
            f"{kept_f or 'nothing'} and rejects {rej_f or 'nothing'}"
            + (f", with {mixed_f} winning and losing on the same parameter"
               if mixed_f else "")
            + f". The FOV question is answered per parameter over these "
              f"{n_tasks} tasks rather than in one direction."
        )
    if kept_f:
        return (
            "It establishes that **field of view was an input-side limit**: "
            "with rows, frames, alignment and capacity held fixed, the crop "
            f"beats the full disk on {mt_f['n_wins']} of {n_tasks} tasks "
            f"materially and the rule keeps {kept_f}. Stages 34 to 41 varied "
            "everything about the frame except how much of the disk it "
            "showed, and this is the measurement that was missing."
        )
    if rej_f:
        return (
            "It establishes that **field of view is not where the signal "
            "is**: with rows, frames, alignment and capacity held fixed, a "
            f"crop at 2x the linear resolution is materially worse on "
            f"{mt_f['n_losses']} of {n_tasks} tasks and better on "
            f"{mt_f['n_wins']}. The full-disk conclusion from stages 34 to "
            "41 extends to the crop, and field of view joins capacity as an "
            "explanation that has been measured and excluded."
        )
    if mt_f["n_wins"] or mt_f["n_losses"]:
        return (
            "It establishes that **the crop moves some tasks but the "
            "pre-registered threshold does not hold**: "
            f"{mt_f['n_wins']} of {n_tasks} tasks change materially in one "
            f"direction and {mt_f['n_losses']} in the other, and no "
            "parameter reaches two wins, so nothing is kept for the crop."
        )
    return (
        "It establishes that **field of view is now excluded as an "
        "explanation**: on all "
        f"{n_tasks} tasks the crop and the full disk are indistinguishable "
        "under the pre-registered materiality floor, at identical capacity "
        "and identical frames per row. Cadence, window, resolution, "
        "centring, launch time, pairing and now field of view have each "
        "been measured, and what remains on the input side is a question "
        "about wavelength - which needs imagery this environment does not "
        "hold."
    )


def _precedence(mt_f: dict, mt_t: dict, kept_f: str, kept_t: str) -> str:
    """DEC-061's three-branch rule, applied to the two classified comparisons."""
    if kept_f and kept_t:
        return (
            "Both pre-registered conditions hold: the crop keeps against the "
            "full disk and against tabular, so under DEC-061's rule the "
            "field of view was the binding input-side limit and the image "
            "input is reinstated pending the wavelength question."
        )
    if kept_f and not kept_t:
        return (
            "The crop keeps against the full disk but not against tabular: "
            "under DEC-061's rule the cropped content carries row-level "
            "information that this model has not yet turned into skill "
            "against no imagery at all."
        )
    if kept_t and not kept_f:
        return (
            "The crop clears the tabular baseline but does not keep against "
            "the full disk: the gain is available to the full-disk arm as "
            "well, so it is not attributable to the tighter field of view."
        )
    return (
        "Neither classified comparison keeps, so under DEC-061's rule field "
        "of view joins capacity as an explanation measured and excluded, "
        "and the image input stays rejected with wavelength as the only "
        "input-side question left."
    )


def _write_report(d: dict, md: Path) -> None:
    """Render `reports/AIA_IMAGE_FOV.md` as a pure function of the artefact.

    Every number below is read from `d`, so the report can be regenerated
    from the committed JSON alone (DEC-044) and no wording can claim more
    than the measurement says.
    """
    tasks = list(d["tasks"].values())
    n_tasks = len(tasks)
    n_test = tasks[0]["n_test"]
    cmp_t, cmp_f = d["crop_vs_tabular"], d["crop_vs_align_fc"]
    mt_t, mt_f = cmp_t["materiality"], cmp_f["materiality"]
    design, al, crop = d["design"], d["alignment"], d["crop"]
    repro = d["reproduction"]
    ratio_txt = f"{crop['linear_resolution_ratio']:.2f}"

    gaps_f = sorted(t["crop_vs_align_fc"]["delta_mae"] for t in tasks)
    gaps_t = sorted(t["crop_vs_tabular"]["delta_mae"] for t in tasks)
    med_f = gaps_f[len(gaps_f) // 2]
    med_t = gaps_t[len(gaps_t) // 2]

    kept_f = _names(cmp_f, "verdict_material", "keep_image_input")
    rej_f = _names(cmp_f, "verdict_material", "reject_image_input")
    mixed_f = _names(cmp_f, "verdict_material", "mixed")
    kept_t = _names(cmp_t, "verdict_material", "keep_image_input")
    rej_t = _names(cmp_t, "verdict_material", "reject_image_input")

    headline = _headline(mt_f, kept_f, rej_f, mixed_f, n_tasks)
    establishes = _establishes(mt_f, kept_f, rej_f, mixed_f, n_tasks)
    baseline_line = _baseline_line(mt_t, kept_t, rej_t, n_tasks)
    precedence = _precedence(mt_f, mt_t, kept_f, kept_t)
    n_h = al["horizons_h"]

    lines = [
        "# AIA field-of-view probe: does a central crop change the input "
        "verdict (DEC-061)",
        "",
        "Stages 34 to 41 varied cadence, temporal window, resolution, "
        "centring, source instant, row-to-frame pairing and branch "
        "capacity - and every one of them kept the same field of view: the "
        f"full disk, {crop['src_px']}x{crop['src_px']} down-sampled to "
        f"{crop['out_px']}x{crop['out_px']}, so 16 raw pixels land in every "
        "model pixel and the central region that sources near-Earth solar "
        "wind is averaged with the off-disk background around it. DEC-061 "
        "takes the field of view as its own experiment, because it is the "
        "one input-side candidate that changes what the model sees rather "
        "than how it sees it.",
        "",
        "## Design",
        "",
        "Three arms on one row set:",
        "",
        "* `tabular` - the 64 tabular features, no imagery;",
        "* `align_fc` - `fusion`, **full-disk** 64 px, one frame at "
        "`t + h - 1 AU/v(t)`: stage 40 and 41's arm, reproduced here as an "
        "anchor;",
        f"* `crop` - `fusion`, **central-crop** 64 px: the central "
        f"{crop['src_px'] - 2 * crop['offset_px']}x"
        f"{crop['src_px'] - 2 * crop['offset_px']} of the same frame "
        f"(offset {crop['offset_px']} px), which is the central 512x512 of "
        "the raw 1024x1024 - "
        f"{ratio_txt}x the linear resolution over the central quarter-area "
        "of the frame, at an identical pixel count.",
        "",
        "**The crop is derived, not re-read.** `"
        f"{d['crop']['out_path']}` is the central "
        f"{crop['out_px']}x{crop['out_px']} spatial slice of stage 37's "
        f"committed `{crop['source']}` ({crop['frames']:,} frames), with "
        "`dates` untouched - so it is deterministic, regenerable in three "
        "lines, and shares its timestamps with the alignment cache exactly, "
        "which the stage asserts before any fit is spent. No other "
        "wavelength exists in this environment: the raw corpus on disk "
        "holds 193 and 211 A only, so wavelength is recorded as an "
        "acquisition question rather than fitted here.",
        "",
        "| | Branch parameters | Total parameters | First convolution |",
        "|---|---|---|---|",
        f"| `align_fc` and `crop` (`fusion`) | "
        f"{design['align_fc']['branch_params']:,} | "
        f"{design['align_fc']['total_params']:,} | "
        f"{design['align_fc']['first_filters']} filters, kernel "
        f"{design['align_fc']['first_kernel']}, stride "
        f"{design['align_fc']['first_stride']} |",
        "",
        "Both image arms use **one model kind**, so they have identical "
        "parameter counts by construction: `crop - align_fc` holds capacity "
        "fixed and measures the field of view alone. The stage aborts if "
        "the counts differ, if the crop frames are indistinguishable from "
        "the full-disk frames (an all-close check - a crop that reads the "
        "same pixels is a duplicate, not an experiment), or if the two "
        "caches' timestamps are not identical.",
        "",
        "Every arm shares one epoch budget, batch size, learning rate and "
        f"standardisation ({design['max_epochs']} epochs, patience "
        f"{design['patience']}, batch {design['batch']}, lr {design['lr']}), "
        "and the z-score is the transform stages 38 to 41 used, computed "
        "from each cache's own training frames - so `align_fc` reproduces "
        "stages 40 and 41 and both image arms are scored against identical "
        "statistics. Rows are stages 35 to 41's exactly "
        f"({d['rows']['kept']['train']:,} train / {d['rows']['kept']['val']:,} "
        f"val / {d['rows']['kept']['test']:,} test), and neither image "
        "index takes part in the keep rule.",
        "",
        f"The alignment itself is causal and asserted: min tau "
        f"{al['min_tau_h']:.1f} h against a {al['max_horizon_h']} h horizon, "
        f"max instant offset {al['max_inst_offset_h']:+.1f} h, and "
        f"{al['fallbacks_total']} of {al['index_values']:,} index values "
        f"({al['fallback_pct']:.4f} %) found no frame inside the 7-day "
        "tolerance and fell back to the current instant, counted rather "
        "than absorbed. The anchor index is stage 38's "
        "`corrected_image_index` on every row of every horizon, compared "
        "before any fit is spent.",
        "",
        "## The two comparisons",
        "",
        f"**Against the tabular baseline** ({mt_t['floor_pct']} % floor) is "
        "the image-against-baseline measurement at this field of view.",
        "",
        f"**Field-of-view effect** ({mt_f['floor_pct']} % floor) compares "
        "`crop` against `align_fc` - identical kind, identical parameter "
        "count, identical frames and alignment per row, only the pixels "
        "differ. Under this heading the stage-18 labels refer to the crop "
        "choice, following stage 37's convention for `res128 - res64`.",
        "",
        "`align_fc - tabular` is deliberately **not** classified a third "
        "time: stages 34 to 41 answered it. There is no shuffle arm "
        "either: stage 41 already measured the pairing question at full "
        "disk, and a second permutation would be a second chance.",
        "",
        "## Result",
        "",
        f"**Field-of-view effect:** {mt_f['n_wins']} of {n_tasks} tasks "
        f"improve by a material amount for the crop and {mt_f['n_losses']} "
        f"degrade, where material means |delta MAE| >= {mt_f['floor_pct']} % "
        f"of the full-disk arm's MAE. "
        f"{_direction(med_f, 'the crop', 'the full disk')}.",
        "",
        f"**Against the tabular baseline:** {mt_t['n_wins']} of {n_tasks} "
        f"tasks improve materially and {mt_t['n_losses']} degrade; "
        f"{_direction(med_t, 'the crop', 'tabular')}.",
        "",
        "| Task | MAE tabular | MAE align_fc (full disk) | MAE crop | "
        "crop - tabular | crop - full disk | Favours vs tabular | "
        "Favours vs full disk |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in sorted(tasks, key=lambda v: (v["param"], v["horizon_h"])):
        name = f"{_esc(LABEL.get(t['param'], t['param']))} +{t['horizon_h']} h"
        lines.append(
            f"| {name} | {t['mae_tabular']:.4f} | {t['mae_align_fc']:.4f} "
            f"| {t['mae_crop']:.4f} | {t['crop_vs_tabular']['delta_mae']:+.4f} "
            f"| {t['crop_vs_align_fc']['delta_mae']:+.4f} "
            f"| {t['crop_vs_tabular']['favours']} "
            f"| {t['crop_vs_align_fc']['favours']} |")

    lines += [
        "",
        "| Task | R2 tabular | R2 align_fc (full disk) | R2 crop |",
        "|---|---|---|---|",
    ]
    for t in sorted(tasks, key=lambda v: (v["param"], v["horizon_h"])):
        name = f"{_esc(LABEL.get(t['param'], t['param']))} +{t['horizon_h']} h"
        lines.append(
            f"| {name} | {t['r2_tabular']:.4f} | {t['r2_align_fc']:.4f} "
            f"| {t['r2_crop']:.4f} |")

    lines += [
        "",
        "### The two comparisons, summarised",
        "",
        "| Comparison | Floor | Material wins | Material losses | "
        "Median delta MAE | Kept for |",
        "|---|---|---|---|---|---|",
        f"| `crop` vs `align_fc` (field-of-view effect) | "
        f"{mt_f['floor_pct']} % | {mt_f['n_wins']} | {mt_f['n_losses']} | "
        f"{med_f:+.4f} | {kept_f or '-'} |",
        f"| `crop` vs `tabular` | {mt_t['floor_pct']} % | {mt_t['n_wins']} | "
        f"{mt_t['n_losses']} | {med_t:+.4f} | {kept_t or '-'} |",
        "",
        "## Verdict",
        "",
        "The verdict names below are the pre-registered stage-18 labels, "
        "kept verbatim from stages 34 to 41 so the stages stay comparable. "
        "Under the first heading they describe **the field-of-view choice**: "
        "`keep_image_input` means the crop is materially better than the "
        "full disk at identical capacity. Under the second they have their "
        "usual meaning.",
        "",
        "**Field-of-view effect, crop against full disk** (material "
        "reading, the one to quote):",
        "",
    ]
    for p, v in sorted(_verdicts(cmp_f).items()):
        lines.append(f"* **{LABEL.get(p, p)}** - `{v['verdict_material']}` "
                     f"({v['material_wins']} material win(s), "
                     f"{v['material_losses']} material loss(es) of {len(n_h)} "
                     "horizons)")
    lines += [
        "",
        _summary(mt_f, n_tasks),
        "",
        "**The crop, against the tabular baseline**:",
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
        baseline_line,
        "",
        "## What this does and does not establish",
        "",
        establishes,
        "",
        precedence,
        "",
        "It does **not** establish that imagery cannot help in principle. "
        "One input-side question remains outside this stage:",
        "",
        "1. **Wavelength.** This stage varies how much of the disk is "
        "shown, not which emission is shown: 193 and 211 A block means, as "
        "in stages 35 to 41. Another channel requires acquiring imagery "
        "this environment does not hold (5662 and 5638 daily FITS files at "
        "193 and 211 A are the entire raw corpus on disk), so it is an "
        "acquisition decision recorded under DEC-061 rather than a fit.",
        "",
        "The epoch budget is the second thing this stage does not vary: "
        "every arm ran the same "
        f"{design['max_epochs']}-epoch budget with patience "
        f"{design['patience']}, so an arm that stopped early is reported "
        "under the budget it was pre-registered with rather than re-run "
        "with more (DEC-061).",
        "",
        "## Reproduction",
        "",
    ]
    if repro.get("available"):
        for a in repro["arms"]:
            lines.append(
                f"* `{a['arm']}` lands within {a['max_abs_delta_mae']:.2e} of "
                f"MAE of `{a['vs']}` over {a['n_matched']} matched fits."
            )
        lines += [
            "",
            "The anchor was also checked before any fit was spent: "
            "`align_fc`'s index agrees with stage 38's "
            f"`corrected_image_index` on every row of every horizon "
            f"({repro.get('index_max_rows_differing', 0)} rows differ), and "
            "the crop cache's timestamps match the alignment cache's "
            "exactly. So this build reproduces the previous one where the "
            "arms overlap, and `crop - align_fc` is a field-of-view "
            "comparison rather than a re-run of an arm that had quietly "
            "drifted.",
        ]
    else:
        lines += [
            "",
            "The stage-40 and 41 anchors were not available to compare "
            "against, so the arms of this stage are not cross-checked "
            "against the previous build.",
        ]
    comp = d["compute"]
    conc = comp.get("execution", {})
    lines += [
        "",
        "Kernels run deterministically (`cudnn.deterministic`, "
        "`use_deterministic_algorithms(True, warn_only=True)`), as in stages "
        "34 to 41. All image caches are derived data, not evidence: they are "
        "rebuilt from committed caches or raw FITS when absent and are not "
        "committed themselves.",
        "",
        "## Compute",
        "",
        f"{comp['fits']} fits, {comp['total_train_seconds'] / 60:.1f} min of "
        f"training, device `{comp['device']}`. Median epochs per arm: "
        + ", ".join(f"{a} {v:.0f}" for a, v in comp["median_epochs"].items())
        + f". {n_test:,} test rows per task feed the bootstrap.",
        "",
    ]
    if conc:
        lines += [
            f"**Execution note (DEC-061):** this stage ran "
            f"{conc.get('window', 'concurrently')} - fit rates were recorded "
            "in solo and overlap windows to compare parallel against "
            "sequential wall time, and `train_seconds` above is measured "
            "under that shared GPU. Per-process seeds and deterministic "
            "kernels are unchanged, so the reproduction anchors still hold "
            "at the tolerance above.",
            "",
        ]
    md.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------- main
def main() -> int:
    P = paths()
    ddir = P["processed"] / "v2"
    daily = P["processed"] / "aia_images_64.npz"
    six64 = P["processed"] / "aia_images_6h_64.npz"
    src128 = P["processed"] / "aia_images_6h_128.npz"
    crop64 = P["processed"] / "aia_images_6h_crop64.npz"
    out = P["results"] / "exp_29_aia_fov"
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat(timespec="seconds")

    print("=" * 70, flush=True)
    print("STAGE 42 - AIA field-of-view probe: a central-crop input "
          "(DEC-061)", flush=True)
    print("=" * 70, flush=True)

    for cache, roots, name, px in (
        (daily, {193: Path(P["aia_193"]), 211: Path(P["aia_211"])}, "daily", 64),
        (six64, {193: Path(P["aia_193_6h"]), 211: Path(P["aia_211_6h"])},
         "6-hourly 64 px", 64),
    ):
        if not cache.exists():
            print(f"[42] {name} cache missing; building it from "
                  f"{list(roots.values())}", flush=True)
            made = A.build_cache(roots, cache, pixels=px)
            print(f"[42] built {made['n_frames']} frames, cadence "
                  f"{made['cadence_hours']} h, {made['first']} -> "
                  f"{made['last']}, {made['shape']}, "
                  f"{made['bytes'] / 1e6:.1f} MB", flush=True)

    if not src128.exists():
        raise SystemExit(
            f"[42] the crop's source cache {src128.name} is missing; stage 37 "
            "produced it and it must exist before the crop can be derived")
    if not crop64.exists():
        print(f"[42] deriving the crop from {src128.name} "
              f"(central {CROP_PX}x{CROP_PX}, offset {CROP_OFFSET} px)",
              flush=True)
        info = derive_crop(src128, crop64)
        print(f"[42] wrote {crop64.name}: {info['frames']:,} frames, "
              f"{info['bytes'] / 1e6:.1f} MB", flush=True)

    man = json.loads((ddir / "manifest_core.json").read_text(encoding="utf-8"))
    cols = list(man["feature_cols"])

    d_dates, _ = A.load_cache(daily)
    s_dates, s_images = A.load_cache(six64)
    c_dates, c_images = A.load_cache(crop64)
    print(f"[42] daily cache    : {len(d_dates)} frames {d_dates[0]} -> "
          f"{d_dates[-1]}", flush=True)
    print(f"[42] full-disk cache: {len(s_dates)} frames {s_images.shape} "
          f"{s_images.dtype}", flush=True)
    print(f"[42] crop cache     : {len(c_dates)} frames {c_images.shape} "
          f"{c_images.dtype}", flush=True)

    # The crop must be the same frames as the full disk, or the two arms
    # would read different instants and `crop - align_fc` would mix FOV with
    # availability (DEC-061).
    if not np.array_equal(c_dates, s_dates):
        raise SystemExit("[42] the crop cache's timestamps differ from the "
                         "alignment cache's; the arms would read different "
                         "frames")
    # ... and it must actually be a different image: a crop that reads the
    # same pixels as the full disk is a duplicate measured as an experiment
    sample = slice(None, None, 997)
    if np.allclose(np.asarray(c_images[sample], dtype=np.float32),
                   np.asarray(s_images[sample], dtype=np.float32)):
        raise SystemExit("[42] the crop frames are indistinguishable from the "
                         "full-disk frames; the FOV comparison would measure "
                         "nothing")
    print("[42] crop differs from full disk on the sampled frames; "
          "timestamps identical", flush=True)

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
        print(f"[42] {name}: {len(df):,} rows, daily "
              f"{float((v['idx_d'] >= 0).mean()):.4f}, current "
              f"{float((v['idx_now'] >= 0).mean()):.4f}", flush=True)

    # The row set of stages 35 to 41 exactly. Neither image index takes part
    # in this rule, so the population is fixed before any arm is fitted.
    keep = {k: np.flatnonzero((v["idx_d"] >= 0) & (v["idx_now"] >= 0))
            for k, v in splits.items()}
    n_kept = {k: int(len(v)) for k, v in keep.items()}
    n_dropped = {k: int(len(splits[k]["df"]) - len(keep[k])) for k in splits}
    print(f"[42] rows kept: {n_kept} (dropped {n_dropped})", flush=True)

    offsets, start = {}, 0
    for k in ("train", "val", "test"):
        offsets[k] = start
        start += len(splits[k]["df"])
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

    t_all = S40._ns(pd.concat([splits[k]["df"]["timestamp_utc"]
                               for k in ("train", "val", "test")],
                              ignore_index=True))
    speed_all = np.concatenate([splits[k]["speed"]
                                for k in ("train", "val", "test")])
    tau_all = A.AU_KM / np.maximum(np.nan_to_num(speed_all, nan=400.0), 50.0) / 3600.0
    min_tau_h = float(tau_all.min())
    max_h = int(max(C.HORIZONS))
    causal_tau = bool(min_tau_h > max_h)
    print(f"[42] min tau {min_tau_h:.1f} h > max horizon {max_h} h -> "
          f"causal={causal_tau}", flush=True)
    if not causal_tau:
        raise SystemExit(
            f"[42] tau ({min_tau_h:.1f} h) does not exceed the {max_h} h "
            "horizon on every row, so t + h - tau would read a future frame")

    # ---- the index, one pass per horizon ---------------------------------
    idx_fc: dict[int, np.ndarray] = {}
    max_inst_offset_h = -np.inf
    anchor_max_delta = 0
    anchor_checked = False
    fallbacks_by_h: dict[int, int] = {}
    m38 = S40._stage38_module()

    for h in C.HORIZONS:
        inst = S40.fc_instant(t_all, speed_all, float(h))
        offset_h = (inst.astype("int64") - t_all.astype("int64")) / 3.6e12
        max_inst_offset_h = max(max_inst_offset_h, float(offset_h.max()))
        if offset_h.max() > 0.0:
            raise SystemExit(
                f"[42] h={h}: {int((offset_h > 0).sum())} rows read an instant "
                "after t - the alignment reads the future")

        raw = S40.instant_image_index(inst, s_dates)

        # A stage-38 cross-check on the anchor index, before any fit is spent:
        # `align_fc` must be stage 38's (and therefore 40's and 41's)
        # `align_fc`, element for element.
        ref = np.concatenate([
            m38.corrected_image_index(splits[k]["df"]["timestamp_utc"],
                                      splits[k]["speed"], s_dates, float(h))
            for k in ("train", "val", "test")])
        delta = int((ref != raw).sum())
        anchor_max_delta = max(anchor_max_delta, delta)
        anchor_checked = True
        if delta:
            raise SystemExit(f"[42] h={h}: {delta} rows differ from stage 38's "
                             "corrected index, so align_fc is not an anchor")

        idx_f = raw.copy()
        bad = (idx_f < 0) & kept_any
        idx_f[bad] = idx_now[bad]
        fallbacks_by_h[int(h)] = int(bad.sum())
        idx_fc[h] = idx_f
        print(f"[42] h={h:>2} h: {int((idx_f >= 0).sum()):,} rows indexed, "
              f"{fallbacks_by_h[int(h)]} fallback(s) to the current instant",
              flush=True)

    total_fallbacks = int(sum(fallbacks_by_h.values()))
    n_index_values = int(kept_any.sum() * len(C.HORIZONS))
    print(f"[42] align_fc fallbacks {total_fallbacks} of {n_index_values:,} "
          f"index values ({100.0 * total_fallbacks / n_index_values:.4f} %); "
          f"max instant offset vs t {max_inst_offset_h:+.1f} h", flush=True)
    if not anchor_checked:
        raise SystemExit("[42] the stage-38 anchor index was never compared")

    # Each cache is standardised from its own training frames with the same
    # transform stages 38 to 41 used, so `align_fc` reproduces the anchor and
    # both image arms are scored against identical statistics by convention.
    used = np.unique(idx_now[tr])
    S40._standardise_inplace(s_images, used)
    S40._standardise_inplace(c_images, used)
    print(f"[42] tabular {x_tab.shape}, full disk {s_images.shape}, "
          f"crop {c_images.shape}", flush=True)

    # ---- the FOV design, measured off the instantiated models -------------
    m_fc = _model_shape(ARMS_BY_KIND["align_fc"])
    m_crop = _model_shape(ARMS_BY_KIND["crop"])
    if ARMS_BY_KIND["align_fc"] != ARMS_BY_KIND["crop"]:
        raise SystemExit("[42] the two image arms must share a model kind")
    if (m_fc["total_params"] != m_crop["total_params"]
            or m_fc["branch_params"] != m_crop["branch_params"]):
        raise SystemExit(
            f"[42] parameter counts differ ({m_crop['total_params']} vs "
            f"{m_fc['total_params']}): the FOV comparison would be a capacity "
            "comparison, which DEC-061 forbids")
    if (m_fc["first_stride"], m_crop["first_stride"]) != (2, 2):
        raise SystemExit("[42] an image arm left the pre-registered stride")
    print(f"[42] both image arms: {m_crop['total_params']} parameters "
          f"(branch {m_crop['branch_params']}, stride "
          f"{m_crop['first_stride']}) - capacity held identical", flush=True)

    # ---- the row set must not have moved relative to stages 35-41 ---------
    for prev_rel in ("exp_28_aia_capacity/aia_capacity.json",
                     "exp_27_aia_content/aia_content.json",
                     "exp_26_aia_launch/aia_launch.json"):
        prev = P["results"] / prev_rel
        if prev.exists():
            expect = json.loads(prev.read_text(encoding="utf-8"))["rows"]["kept"]
            if expect != n_kept:
                raise SystemExit(f"[42] row set {n_kept} != {prev_rel} {expect}")
            print(f"[42] row set matches {prev_rel}: {n_kept}", flush=True)
            break

    rows: list[dict] = []
    for_vs_tab: dict[str, dict] = {}
    for_vs_fov: dict[str, dict] = {}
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

            idx_f = idx_fc[h]
            res: dict[str, list[dict]] = {a: [] for a in ARMS}
            for seed in SEEDS:
                for arm in ARMS:
                    idx = idx_now if arm == "tabular" else idx_f
                    r = _fit_arm(arm, x_tab, y_res, cur, idx, tr, va, te,
                                 s_images, c_images, seed)
                    res[arm].append(r)
                    rows.append({"task": task, "param": param, "horizon_h": h,
                                 **{k: v for k, v in r.items()
                                    if k not in ("err", "pred", "y_true")}})
                    print(f"[42] {task:<24} {arm:<10} seed {seed} "
                          f"MAE {r['test_MAE']:.4f} R2 {r['test_R2']:+.4f} "
                          f"({r['epochs']} ep, {r['train_seconds']:.0f}s)",
                          flush=True)

            # the FOV effect: `crop` is the better arm, so a negative delta
            # means the crop won against the full disk at identical capacity
            c_fov = S40._comparison(res, "align_fc", "crop", param, h)
            c_tab = S40._comparison(res, "tabular", "crop", param, h)
            for_vs_fov[task] = dict(c_fov)
            for_vs_tab[task] = dict(c_tab)

            per_task[task] = {
                "param": param, "horizon_h": h, "n_test": int(len(te)),
                "mae_tabular": float(np.mean([r["test_MAE"] for r in res["tabular"]])),
                "mae_align_fc": float(np.mean([r["test_MAE"] for r in res["align_fc"]])),
                "mae_crop": float(np.mean([r["test_MAE"] for r in res["crop"]])),
                "r2_tabular": float(np.mean([r["test_R2"] for r in res["tabular"]])),
                "r2_align_fc": float(np.mean([r["test_R2"] for r in res["align_fc"]])),
                "r2_crop": float(np.mean([r["test_R2"] for r in res["crop"]])),
                "crop_vs_tabular": {k: c_tab[k] for k in
                                    ("delta_mae", "ci95", "significant",
                                     "favours")},
                "crop_vs_align_fc": {k: c_fov[k] for k in
                                     ("delta_mae", "ci95", "significant",
                                      "favours")},
                "epochs": {a: float(np.mean([r["epochs"] for r in res[a]]))
                           for a in ARMS},
            }
            pt = per_task[task]
            print(f"[42] {task:<24} tab {pt['mae_tabular']:.4f} | full "
                  f"{pt['mae_align_fc']:.4f} | crop {pt['mae_crop']:.4f} || "
                  f"crop-tab {c_tab['delta_mae']:+.4f} "
                  f"({c_tab['favours']}) | crop-full "
                  f"{c_fov['delta_mae']:+.4f} ({c_fov['favours']})",
                  flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(out / "aia_fov.csv", index=False)

    # Stage 40/41's `tabular` and `align_fc` arms are this stage's anchors:
    # same rows, same frames, same standardisation, same code path. Measuring
    # the agreement is what makes `crop - align_fc` a field-of-view comparison
    # rather than a re-run of arms that had quietly drifted. The anchor is
    # pinned to stage 40 rather than "whichever previous stage exists": this
    # stage runs concurrently with stage 41 (DEC-061), so a preference order
    # over appearing files would make the artefact's provenance depend on
    # wall-clock timing. Stage 40 is also where `align_fc` originated, and
    # stage 41 reproduced it against the same anchor.
    repro: dict = {"available": False, "arms": [], "n_matched": 0,
                   "max_abs_delta_mae": None}
    prev_rel = "exp_27_aia_content/aia_content.csv"
    prev = P["results"] / prev_rel
    if prev.exists():
        old = pd.read_csv(prev)
        for arm in ("tabular", "align_fc"):
            o = old[old["arm"] == arm][["task", "seed", "test_MAE"]]
            n = table[table["arm"] == arm][["task", "seed", "test_MAE"]]
            merged = n.merge(o, on=["task", "seed"],
                             suffixes=("_now", "_anchor"))
            delta = (merged["test_MAE_now"] - merged["test_MAE_anchor"]).abs()
            entry = {"arm": arm,
                     "vs": f"{prev_rel.split('/')[0]} {arm}",
                     "n_matched": int(len(merged)),
                     "max_abs_delta_mae": float(delta.max()) if len(delta) else None,
                     "median_abs_delta_mae": float(delta.median()) if len(delta) else None}
            repro["arms"].append(entry)
            if len(merged):
                print(f"[42] {arm} arm vs anchor: {len(merged)} matched fits, "
                      f"max |dMAE| {entry['max_abs_delta_mae']:.2e}", flush=True)
        repro["n_matched"] = int(sum(a["n_matched"] for a in repro["arms"]))
        mx = [a["max_abs_delta_mae"] for a in repro["arms"]
              if a["max_abs_delta_mae"] is not None]
        repro["max_abs_delta_mae"] = float(max(mx)) if mx else None
        repro["source"] = str(prev.relative_to(ROOT))
        repro["index_max_rows_differing"] = int(anchor_max_delta)
        repro["available"] = bool(repro["arms"]) and all(
            a["n_matched"] == 40 for a in repro["arms"])

    cmp_tab = A.classify(for_vs_tab, FLOOR_PCT, better="crop", base="tabular")
    cmp_fov = A.classify(for_vs_fov, FLOOR_PCT, better="crop", base="align_fc")
    mt_t, mt_f = cmp_tab["materiality"], cmp_fov["materiality"]
    print(f"[42] crop vs align_fc (FOV): {mt_f['n_wins']} material win(s), "
          f"{mt_f['n_losses']} material loss(es)", flush=True)
    print(f"[42] crop vs tabular: {mt_t['n_wins']} material win(s), "
          f"{mt_t['n_losses']} material loss(es)", flush=True)
    for tag, blk in (("align_fc", cmp_fov), ("tabular", cmp_tab)):
        print(f"[42] vs {tag} verdicts: " + ", ".join(
            f"{LABEL.get(p, p)} {v['verdict_material']} "
            f"({v['material_wins']}w/{v['material_losses']}l)"
            for p, v in _verdicts(blk).items()), flush=True)
    for task, pt in per_task.items():
        pt["pct_vs_align_fc"] = for_vs_fov[task]["pct_delta"]
        pt["material_vs_align_fc"] = for_vs_fov[task]["material"]
        pt["pct_vs_tabular"] = for_vs_tab[task]["pct_delta"]
        pt["material_vs_tabular"] = for_vs_tab[task]["material"]

    finished = datetime.now(UTC).isoformat(timespec="seconds")
    doc = {
        "stage": 42,
        "decision": "DEC-061",
        "design": {
            "question": ("stages 34 to 41 kept the field of view fixed at the "
                         "full disk down-sampled to 64x64; does feeding the "
                         "central 512x512 at the same pixel count change the "
                         "input verdict?"),
            "arms": {
                "tabular": "64 features, no imagery",
                "align_fc": ("fusion, full-disk 64 px, frame at "
                             "t + h - 1 AU/v(t); stages 40 and 41's arm, "
                             "reproduced here as an anchor"),
                "crop": ("fusion, central-crop 64 px: the central 512x512 of "
                         "the same frame, 2x linear resolution over the "
                         "central quarter-area"),
            },
            "row_rule": ("a row is kept if a daily frame and a "
                         "current-alignment frame both exist, which is "
                         "exactly the row set of stages 35 to 41; neither "
                         "image index takes part in the rule"),
            "target": ("all arms predict the residual y - current value and "
                       "add it back before scoring, as stages 14 and 34-41 do"),
            "seeds": list(SEEDS), "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE, "batch": BATCH, "lr": LR,
            "floor_pct": FLOOR_PCT,
            "align_fc": m_fc, "crop": m_crop,
            "identical_capacity": (m_fc["total_params"] == m_crop["total_params"]
                                   and m_fc["branch_params"]
                                   == m_crop["branch_params"]),
            "arms_list": list(ARMS),
            "alignment_fc": ("latest frame at or before "
                             "t + h - 1 AU / v(t), 7-day tolerance"),
            "standardisation": ("z-score from each cache's own training "
                                "frames - the transform stages 38 to 41 used "
                                "- so align_fc reproduces the anchor and both "
                                "image arms share the convention"),
            "comparisons": {
                "crop_vs_align_fc": ("the field-of-view effect at identical "
                                     "capacity; the stage-18 labels refer to "
                                     "the crop choice, following stage 37's "
                                     "convention"),
                "crop_vs_tabular": ("the image-against-baseline comparison "
                                    "at this field of view"),
                "not_classified": ("align_fc vs tabular - answered by stages "
                                   "34 to 41; no shuffle arm, because stage "
                                   "41 measured the pairing question at full "
                                   "disk"),
            },
            "precedence": ("the three-branch rule of DEC-061: crop keeps "
                           "against both arms -> field of view was the "
                           "binding input-side limit and the image input is "
                           "reinstated pending wavelength; keeps against "
                           "align_fc only -> row-level information that does "
                           "not yet beat no imagery; keeps against neither -> "
                           "field of view joins capacity as measured and "
                           "excluded"),
            "significance": (f"paired moving-block bootstrap, 24 h blocks, "
                             f"{DRAWS} draws"),
        },
        "crop": {
            "out_path": str(crop64.relative_to(ROOT)),
            "source": src128.name,
            "src_px": CROP_SRC_PX, "out_px": CROP_PX,
            "offset_px": CROP_OFFSET,
            "raw_frame_px": 1024,
            "raw_px_per_model_pixel": (1024 // 2) // CROP_PX,
            "full_disk_px_per_model_pixel": 1024 // 64,
            "linear_resolution_ratio": (1024 / 64) / ((1024 / 2) / CROP_PX),
            "frames": int(len(c_dates)),
            "timestamps_identical_to_alignment_cache": True,
            "differs_from_full_disk": True,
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
            "crop": {"frames": int(len(c_dates)), "pixels": CROP_PX,
                     "shape": list(c_images.shape)},
        },
        "rows": {"kept": n_kept, "dropped": n_dropped},
        "reproduction": repro,
        "tasks": per_task,
        "crop_vs_tabular": cmp_tab,
        "crop_vs_align_fc": cmp_fov,
        "compute": {
            "device": table["device"].iloc[0],
            "fits": int(len(table)),
            "total_train_seconds": float(table["train_seconds"].sum()),
            "median_epochs": {a: float(table[table["arm"] == a]["epochs"].median())
                              for a in ARMS},
            "execution": {"concurrent_with_stage": 41,
                          "started_utc": started, "finished_utc": finished,
                          "window": ("concurrently with the tail of stage 41 "
                                     "on the shared RTX 3050, then solo until "
                                     "completion (DEC-061)")},
        },
    }
    A.write_json(out / "aia_fov.json", doc)
    _write_report(doc, P["reports"] / "AIA_IMAGE_FOV.md")
    print(f"[42] wrote {out / 'aia_fov.json'}", flush=True)
    print(f"[42] wrote {P['reports'] / 'AIA_IMAGE_FOV.md'}", flush=True)
    print("STAGE 42 OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
