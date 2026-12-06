"""Stage 41 - AIA capacity probe: re-ask the content question with a wider
convolutional branch (DEC-060).

Stage 40 measured that destroying the row-to-frame pairing *helps*, and its
report closes by naming the two limits it did not touch - capacity first, then
wavelength and field of view. Capacity is the one of the two that can be varied
without changing the input, so it is the one measured here.

Four arms on one row set:

  * ``tabular``       - the 64 tabular features, no imagery;
  * ``align_fc``      - ``fusion``, frame at ``t + h - 1 AU/v(t)``: stage 40's
                        arm, and therefore the reproduction anchor;
  * ``wide``          - ``fusion_wide``, **the same frames** and the same
                        alignment, through a branch 3.95x wider;
  * ``wide_shuffle``  - ``fusion_wide``, the same frames ``wide`` reads, with
                        the row-to-frame pairing permuted within each split.

``fusion_wide`` changes the channel counts (32/64 instead of 16/32) and the
embedding width (128 instead of 64) and nothing else: same convolutions, same
kernels, same strides, same pooling, same head depth and widths. The branch
grows 38,288 -> 151,328 parameters and the network 63,121 -> 184,353, so this
is a capacity measurement and not a re-architecture.

Two comparisons are classified under the pre-registered stage-18 rule:

  * ``wide - wide_shuffle`` - the content probe at width, and the decisive one,
    because it is the only pair whose capacity is identical by construction;
  * ``wide - tabular``      - the standing image-against-baseline comparison at
                              width.

One comparison is measured and deliberately **not** classified:

  * ``wide - align_fc`` - the manipulation check on capacity. Both arms already
    have imagery, so the stage-18 keep/reject labels would mean something else
    under that heading (DEC-060).

``wide_shuffle - tabular`` is not classified either: it is exactly the
difference of the two deltas above.

Artefacts
---------
  results/exp_28_aia_capacity/aia_capacity.csv
  results/exp_28_aia_capacity/aia_capacity.json
  reports/AIA_IMAGE_CAPACITY.md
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


def _load_sibling(script: str, name: str):
    """Load a sibling stage script for helpers this one must not re-derive."""
    import importlib.util

    p = ROOT / "scripts" / script
    spec = importlib.util.spec_from_file_location(name, p)
    if spec is None or spec.loader is None:
        raise SystemExit(f"[41] cannot load {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Stage 40's index, permutation, standardisation, comparison and shape helpers,
# imported rather than copied. A copy that had drifted would make both anchors
# of this stage meaningless: `align_fc` has to reproduce stage 40's arm, and
# `wide_shuffle` has to destroy exactly the pairing stage 40 already committed
# (DEC-060 reuses that draw on purpose, rather than drawing a second one).
S40 = _load_sibling("40_aia_content.py", "stage40_capacity_anchor")

SEEDS = (42, 43)
ARMS = ("tabular", "align_fc", "wide", "wide_shuffle")
# `wide` and `wide_shuffle` share a kind on purpose: identical parameter counts
# by construction, so the content probe cannot be explained by capacity. `wide`
# against `align_fc` is the opposite - deliberately unequal, and the stage
# reports both counts instead of aborting (DEC-060).
ARMS_BY_KIND = {"tabular": "tabular", "align_fc": "fusion",
                "wide": "fusion_wide", "wide_shuffle": "fusion_wide"}
MAX_EPOCHS = 30
PATIENCE = 5
BATCH = 512
LR = 1e-3
DRAWS = 2000
# unchanged from stages 18 and 34 to 40, and for the same reason (DEC-048)
FLOOR_PCT = 0.5
# stage 40's draw, reused unchanged: one seed, one position permutation per
# split, drawn once and applied to every horizon and both model seeds
SHUFFLE_SEED = S40.SHUFFLE_SEED
MIN_CHANGED_PCT = S40.MIN_CHANGED_PCT

LABEL = dict(S40.LABEL)


# ------------------------------------------------------------------- model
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


def _not_classified(per_task: dict, better: str, base: str) -> dict:
    """Materiality counts for the capacity check, with **no** verdict strings.

    `aia_image.classify` is used for the counting so the numbers cannot
    disagree with the two classified comparisons, but only its `materiality`
    block is kept: DEC-060 forbids a keep/reject verdict here, because both
    arms already carry imagery and the stage-18 labels mean the image input
    rather than the branch width.
    """
    blk = A.classify(per_task, FLOOR_PCT, better=better, base=base)
    return {
        "materiality": blk["materiality"],
        "classified": False,
        "reason": ("measured but not classified: both arms already have "
                   "imagery, so the stage-18 keep/reject labels would mean "
                   "something else under this heading (DEC-060)"),
    }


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


def _capacity_line(mt_a: dict, n_tasks: int, ratio: str) -> str:
    """The manipulation check, in one sentence chosen from the counts."""
    n_w, n_l = mt_a["n_wins"], mt_a["n_losses"]
    if n_w and n_l:
        return (f"The capacity check itself splits: the {ratio}x wider branch is "
                f"materially better on {n_w} of {n_tasks} tasks and materially "
                f"worse on {n_l}, so more capacity is not uniformly an "
                f"improvement.")
    if n_w:
        return (f"The capacity check shows the probe really did move the model: "
                f"the {ratio}x wider branch is materially better on {n_w} of "
                f"{n_tasks} tasks and worse on none.")
    if n_l:
        return (f"The capacity check says the extra width costs more than it "
                f"buys: the {ratio}x wider branch is materially worse on {n_l} of "
                f"{n_tasks} tasks and better on none.")
    return (f"The capacity check is flat: the {ratio}x wider branch is "
            f"indistinguishable from the narrow one on all {n_tasks} tasks "
            f"under the same {mt_a['floor_pct']} % floor, so this width change "
            f"moved nothing measurable.")


def _baseline_line(mt_t: dict, kept_t: str, rej_t: str, n_tasks: int) -> str:
    n_w, n_l = mt_t["n_wins"], mt_t["n_losses"]
    head = (f"Against the tabular baseline the wide arm is materially better on "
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


def _headline(mt_c: dict, kept_c: str, rej_c: str, mixed_c: str,
              n_tasks: int) -> str:
    """The verdict sentence, chosen from the content-probe counts and nothing else.

    The content probe is the decisive comparison because its two arms have
    identical capacity by construction (DEC-060), so only it may decide the
    stage's reading of the input.
    """
    if (kept_c and rej_c) or mixed_c:
        return (
            "So the content probe at width splits rather than answering: with "
            "rows, frames, alignment, seeds and capacity held fixed between its "
            "two arms, destroying only the pairing moves "
            f"{mt_c['n_wins']} of {n_tasks} tasks by a material amount in one "
            f"direction and {mt_c['n_losses']} in the other"
            + (f", with {mixed_c} reaching both thresholds on the same "
               "parameter" if mixed_c else "")
            + ". Content is therefore not uniformly useless, and it is not "
              "uniformly useful either - the pre-registered rule keeps "
              f"{kept_c or 'nothing'} and rejects {rej_c or 'nothing'}."
        )
    if kept_c:
        return (
            "So a wider branch does read the frames: with rows, frames, "
            "alignment, seeds and capacity held fixed, the correctly-paired "
            f"frame beats the shuffled one on {mt_c['n_wins']} of {n_tasks} "
            f"tasks by a material amount and loses {mt_c['n_losses']}, which "
            f"keeps {kept_c} for the image input. Stage 40's flat content "
            "probe was therefore an encoder limit rather than a statement "
            "about the input, and capacity is what it was missing."
        )
    if rej_c:
        return (
            "So a wider branch does not rescue the content either: with rows, "
            "frames, alignment, seeds and capacity held fixed between its two "
            f"arms, giving the branch the wrong frame is materially better on "
            f"{mt_c['n_losses']} of {n_tasks} tasks and worse on "
            f"{mt_c['n_wins']}, and the pre-registered rule rejects "
            f"{rej_c or 'nothing'}. Capacity is therefore not the binding "
            "limit: the encoder had room to read these frames, and reading "
            "them at the right row still does not help."
        )
    if mt_c["n_wins"] or mt_c["n_losses"]:
        return (
            "So the content probe at width moves some tasks but no parameter "
            "reaches the two-win threshold: with rows, frames, alignment, "
            "seeds and capacity held fixed it changes "
            f"{mt_c['n_wins']} of {n_tasks} tasks materially in one direction "
            f"and {mt_c['n_losses']} in the other, so the pre-registered rule "
            "keeps nothing for content."
        )
    return (
        "So the content probe is flat at width too: with rows, frames, "
        "alignment, seeds and capacity held fixed between its two arms, "
        f"destroying only the pairing changes nothing by a material amount on "
        f"any of the {n_tasks} tasks. A much larger branch reads these frames "
        "no better than stage 38's, which rules encoder capacity out as the "
        "reason."
    )


def _precedence(mt_c: dict, mt_t: dict, kept_c: str, kept_t: str) -> str:
    """DEC-060's precedence rule, applied to the two classified comparisons."""
    if kept_t and kept_c:
        return (
            "Both pre-registered conditions hold: the content probe keeps and "
            "the wide arm clears the tabular baseline, so under DEC-060's "
            "precedence rule the gain is read as **row-level imagery**."
        )
    if kept_t and not kept_c:
        return (
            "The baseline win above is **not** read as row-level imagery. The "
            "content probe did not keep, so the same gain is available to the "
            "shuffled arm - identical capacity, wrong frame for every row - and "
            "under DEC-060's precedence rule it is attributed to the extra "
            "parameters or to the frames' marginal distribution instead."
        )
    if kept_c and not kept_t:
        return (
            "The content probe keeps but the wide arm does not clear the "
            "tabular baseline: the frames carry row-level information that "
            "this model has not yet turned into skill against no imagery at "
            "all."
        )
    return (
        "Neither classified comparison keeps, so under DEC-060's precedence "
        "rule the image input stays rejected and capacity is recorded as the "
        "explanation that has now been tested rather than assumed."
    )


def _establishes(mt_c: dict, mt_a: dict, kept_c: str, rej_c: str,
                 mixed_c: str, n_tasks: int, ratio: str) -> str:
    if (kept_c and rej_c) or mixed_c:
        return (
            "It establishes that **the pairing matters for some parameters and "
            "not others at this capacity too**: the pre-registered rule keeps "
            f"{kept_c or 'nothing'} and rejects {rej_c or 'nothing'}"
            + (f", with {mixed_c} winning and losing on the same parameter"
               if mixed_c else "")
            + ". The content question stays answered per parameter rather than "
              f"in one direction, and no single sentence about \"the input\" "
              f"is supported by these {n_tasks} tasks."
        )
    if kept_c:
        return (
            "It establishes that **capacity was the binding limit on the "
            "content question**: with rows, frames, alignment and seeds held "
            f"fixed, the correctly-paired arm beats the shuffled one on "
            f"{mt_c['n_wins']} of {n_tasks} tasks materially at "
            f"{ratio}x the branch width, which the pre-registered rule keeps "
            f"for {kept_c}. Stage 40 measured the pairing as irrelevant; this "
            "one shows the frames were worth reading after all, and the "
            "encoder was what stood between them and the target."
        )
    if rej_c:
        return (
            "It establishes that **capacity is not where the signal is**: with "
            "rows, frames, alignment and seeds held fixed, a branch "
            f"{ratio}x wider still reads the wrong frame better than the right "
            f"one on {mt_c['n_losses']} of {n_tasks} tasks and worse on "
            f"{mt_c['n_wins']}. The encoder had the room, so stage 40's "
            "conclusion stands for a reason that is now measured rather than "
            "assumed - and combined with stages 34 to 40, the evidence points "
            "at the input itself: full-disk 193 and 211 A block means carry no "
            "usable signal for these targets at these horizons."
        )
    if mt_c["n_wins"] or mt_c["n_losses"]:
        return (
            "It establishes that **content is not the binding constraint at the "
            f"pre-registered threshold even with {ratio}x the capacity**: the "
            f"probe moves {mt_c['n_wins']} of {n_tasks} tasks materially in "
            f"one direction and {mt_c['n_losses']} in the other, but no "
            "parameter reaches two wins, so nothing is kept for content."
        )
    flat_cap = (mt_a["n_wins"] == 0 and mt_a["n_losses"] == 0)
    return (
        "It establishes that **encoder capacity is now excluded as an "
        "explanation**: on all "
        f"{n_tasks} tasks a branch {ratio}x wider leaves the content probe "
        "exactly where stage 40 left it - the correctly-paired frame and a "
        "shuffled one indistinguishable under the pre-registered materiality "
        "floor"
        + (", and the wide arm is indistinguishable from the narrow one on "
           "every task as well, so the extra width bought nothing at all"
           if flat_cap else "")
        + ". After cadence, window, resolution, centring, launch time and "
          "pairing have each been tested, the last architecture-side reason "
          "for the image input's failure has been measured rather than "
          "argued, and what remains is a question about the imagery itself."
    )


def _write_report(d: dict, md: Path) -> None:
    """Render `reports/AIA_IMAGE_CAPACITY.md` as a pure function of the artefact.

    Every number below is read from `d`, so the report can be regenerated from
    the committed JSON alone (DEC-044) and no wording can claim more than the
    measurement says.
    """
    tasks = list(d["tasks"].values())
    n_tasks = len(tasks)
    n_test = tasks[0]["n_test"]
    n_h = d["alignment"]["horizons_h"]
    cmp_c, cmp_t = d["wide_vs_wide_shuffle"], d["wide_vs_tabular"]
    cmp_a = d["wide_vs_align_fc"]
    mt_c, mt_t, mt_a = (cmp_c["materiality"], cmp_t["materiality"],
                        cmp_a["materiality"])
    design, shuf, al = d["design"], d["shuffle"], d["alignment"]
    repro = d["reproduction"]
    ratio = (design["wide"]["branch_params"]
             / design["align_fc"]["branch_params"])
    ratio_txt = f"{ratio:.2f}"

    gaps_c = sorted(t["wide_vs_wide_shuffle"]["delta_mae"] for t in tasks)
    gaps_t = sorted(t["wide_vs_tabular"]["delta_mae"] for t in tasks)
    gaps_a = sorted(t["wide_vs_align_fc"]["delta_mae"] for t in tasks)
    med_c = gaps_c[len(gaps_c) // 2]
    med_t = gaps_t[len(gaps_t) // 2]
    med_a = gaps_a[len(gaps_a) // 2]

    kept_c = _names(cmp_c, "verdict_material", "keep_image_input")
    rej_c = _names(cmp_c, "verdict_material", "reject_image_input")
    mixed_c = _names(cmp_c, "verdict_material", "mixed")
    kept_t = _names(cmp_t, "verdict_material", "keep_image_input")
    rej_t = _names(cmp_t, "verdict_material", "reject_image_input")

    headline = _headline(mt_c, kept_c, rej_c, mixed_c, n_tasks)
    establishes = _establishes(mt_c, mt_a, kept_c, rej_c, mixed_c, n_tasks,
                               ratio_txt)
    capacity_line = _capacity_line(mt_a, n_tasks, ratio_txt)
    baseline_line = _baseline_line(mt_t, kept_t, rej_t, n_tasks)
    precedence = _precedence(mt_c, mt_t, kept_c, kept_t)

    lines = [
        "# AIA capacity probe: does a wider branch change the content verdict "
        "(DEC-060)",
        "",
        "Stage 40 kept every frame and destroyed only the row-to-frame pairing, "
        "and found that destroying it *helps* - so the pairing is not where the "
        "signal is. Its report then closed by naming two limits it had not "
        "touched, capacity first: the branch is stage 38's, at "
        f"{design['align_fc']['branch_params']:,} parameters, and a content "
        "signal too weak for that encoder would appear as no signal at all. "
        "DEC-058 rejected a larger branch *for that stage* because capacity is "
        "not content. This stage takes that rejected alternative as its own "
        "experiment.",
        "",
        "## Design",
        "",
        "Four arms on one row set:",
        "",
        "* `tabular` - the 64 tabular features, no imagery;",
        "* `align_fc` - `fusion`, one frame at `t + h - 1 AU/v(t)`: stage 40's "
        "arm, reproduced here as an anchor;",
        f"* `wide` - `fusion_wide`, **the same frames** and the same "
        "alignment, through a branch "
        f"{ratio_txt}x wider;",
        "* `wide_shuffle` - `fusion_wide`, the same frames `wide` reads, with "
        "the row-to-frame pairing permuted within each split.",
        "",
        "`fusion_wide` keeps the two convolutions, the kernel sizes, the strides "
        "and the pooling exactly as they are, and changes only the channel "
        "counts (32/64 instead of 16/32) and the embedding width (128 instead "
        "of 64):",
        "",
        "| | Branch parameters | Total parameters | First convolution |",
        "|---|---|---|---|",
        f"| `align_fc` (`fusion`) | {design['align_fc']['branch_params']:,} | "
        f"{design['align_fc']['total_params']:,} | "
        f"{design['align_fc']['first_filters']} filters, kernel "
        f"{design['align_fc']['first_kernel']}, stride "
        f"{design['align_fc']['first_stride']} |",
        f"| `wide` / `wide_shuffle` (`fusion_wide`) | "
        f"{design['wide']['branch_params']:,} | "
        f"{design['wide']['total_params']:,} | "
        f"{design['wide']['first_filters']} filters, kernel "
        f"{design['wide']['first_kernel']}, stride "
        f"{design['wide']['first_stride']} |",
        "",
        "The head keeps its depth and widths (128 - 64 - 1) and widens only in "
        "the first layer, because the embedding it absorbs does - so the "
        "*branch* is the thing that changed, which is what makes "
        "`wide - align_fc` a capacity measurement rather than a "
        "re-architecture.",
        "",
        "**The stage aborts rather than compares if the design is not what "
        "DEC-060 pre-registered.** `wide` and `wide_shuffle` must have "
        f"identical parameter counts ({design['wide']['total_params']:,} in "
        "both, of which "
        f"{design['wide']['branch_params']:,} in the branch), or the content "
        "probe would be a capacity comparison; `wide` and `align_fc` must "
        "**differ**, or the capacity probe would measure nothing. The kind is "
        "registered in `MODEL_KINDS`, from which `IMAGE_KINDS` is derived, so a "
        "kind that forgot to feed pixels raises before a fit is spent instead "
        "of training blind.",
        "",
        "Every arm shares one epoch budget, batch size, learning rate and "
        "standardisation "
        f"({design['max_epochs']} epochs, patience {design['patience']}, batch "
        f"{design['batch']}, lr {design['lr']}), and the z-score is the "
        "transform stages 38, 39 and 40 used, so `align_fc` reproduces stage "
        "40 and all three image arms are scored against identical statistics. "
        "Rows are stages 35 to 40's exactly "
        f"({d['rows']['kept']['train']:,} train / {d['rows']['kept']['val']:,} "
        f"val / {d['rows']['kept']['test']:,} test), and neither image index "
        "takes part in the keep rule.",
        "",
        "**The permutation is stage 40's, reused unchanged.** Seed "
        f"{design['shuffle']['seed']}, drawn once per split over the kept rows "
        "of that split only, so no frame crosses a split boundary; the same "
        "position permutation is applied to every horizon and reused for both "
        "model seeds. The stage aborts if a split's frame multiset changes or "
        f"if fewer than {design['shuffle']['min_changed_pct_threshold']:.0f} % "
        "of rows actually move; the observed minimum across horizons is "
        f"{shuf['changed_pct_min']:.4f} %. "
        f"{shuf['fixed_points_total']} rows across all horizons keep their own "
        "frame by coincidence, counted rather than assumed away.",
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
        "`wide` and `wide_shuffle` therefore see **the same frames in the same "
        "split** and have **the same parameter count**; only which row reads "
        "which frame differs. That is what makes `wide - wide_shuffle` a "
        "statement about the pairing and nothing else.",
        "",
        "## The three comparisons",
        "",
        f"**Content probe at width** ({mt_c['floor_pct']} % floor) asks whether "
        "the correctly-paired frame beats a shuffled one with the branch "
        f"{ratio_txt}x wider, holding rows, frames, alignment, seeds, head and "
        "parameter count fixed. This is the decisive comparison, because it is "
        "the only pair whose capacity is identical by construction.",
        "",
        f"**Against the tabular baseline** ({mt_t['floor_pct']} % floor) is the "
        "standing image-against-baseline measurement at this capacity.",
        "",
        f"**Capacity check** ({mt_a['floor_pct']} % floor) compares `wide` "
        "against `align_fc`, which is stage 40's arm. It is measured with the "
        "same bootstrap and the same materiality floor but is **not "
        "classified**: both arms already have imagery, so the stage-18 "
        "`keep_image_input` / `reject_image_input` labels would mean something "
        "else under that heading (DEC-060).",
        "",
        "`wide_shuffle - tabular` is deliberately **not** classified a third "
        "time: it is exactly the difference of the two deltas above, and a "
        "third classification would be a third chance to find something.",
        "",
        "## Result",
        "",
        f"**Content probe at width:** {mt_c['n_wins']} of {n_tasks} tasks "
        f"improve by a material amount for the correctly-paired arm and "
        f"{mt_c['n_losses']} degrade, where material means |delta MAE| >= "
        f"{mt_c['floor_pct']} % of the shuffled arm's MAE. "
        f"{_direction(med_c, 'the paired arm', 'the shuffled arm')}.",
        "",
        f"**Capacity check:** {mt_a['n_wins']} of {n_tasks} tasks improve "
        f"materially for the wider branch and {mt_a['n_losses']} degrade; "
        f"{_direction(med_a, 'the wide arm', 'the narrow arm')}.",
        "",
        f"**Against the tabular baseline:** {mt_t['n_wins']} of {n_tasks} tasks "
        f"improve materially and {mt_t['n_losses']} degrade; "
        f"{_direction(med_t, 'the wide arm', 'tabular')}.",
        "",
        "| Task | MAE tabular | MAE align_fc | MAE wide | MAE wide shuffled "
        "| wide - tabular | wide - align_fc | wide - shuffled | Favours vs "
        "tabular | Favours vs shuffled |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in sorted(tasks, key=lambda v: (v["param"], v["horizon_h"])):
        name = f"{_esc(LABEL.get(t['param'], t['param']))} +{t['horizon_h']} h"
        lines.append(
            f"| {name} | {t['mae_tabular']:.4f} | {t['mae_align_fc']:.4f} "
            f"| {t['mae_wide']:.4f} | {t['mae_wide_shuffle']:.4f} "
            f"| {t['wide_vs_tabular']['delta_mae']:+.4f} "
            f"| {t['wide_vs_align_fc']['delta_mae']:+.4f} "
            f"| {t['wide_vs_wide_shuffle']['delta_mae']:+.4f} "
            f"| {t['wide_vs_tabular']['favours']} "
            f"| {t['wide_vs_wide_shuffle']['favours']} |")

    lines += [
        "",
        "| Task | R2 tabular | R2 align_fc | R2 wide | R2 wide shuffled |",
        "|---|---|---|---|---|",
    ]
    for t in sorted(tasks, key=lambda v: (v["param"], v["horizon_h"])):
        name = f"{_esc(LABEL.get(t['param'], t['param']))} +{t['horizon_h']} h"
        lines.append(
            f"| {name} | {t['r2_tabular']:.4f} | {t['r2_align_fc']:.4f} "
            f"| {t['r2_wide']:.4f} | {t['r2_wide_shuffle']:.4f} |")

    lines += [
        "",
        "### The three comparisons, summarised",
        "",
        "| Comparison | Classified | Floor | Material wins | Material losses "
        "| Median delta MAE | Kept for |",
        "|---|---|---|---|---|---|---|",
        f"| `wide` vs `wide_shuffle` (content probe, decisive) | yes | "
        f"{mt_c['floor_pct']} % | {mt_c['n_wins']} | {mt_c['n_losses']} | "
        f"{med_c:+.4f} | {kept_c or '-'} |",
        f"| `wide` vs `tabular` | yes | {mt_t['floor_pct']} % | "
        f"{mt_t['n_wins']} | {mt_t['n_losses']} | {med_t:+.4f} | "
        f"{kept_t or '-'} |",
        f"| `wide` vs `align_fc` (capacity check) | no | {mt_a['floor_pct']} % "
        f"| {mt_a['n_wins']} | {mt_a['n_losses']} | {med_a:+.4f} | - |",
        "",
        "## Verdict",
        "",
        "The verdict names below are the pre-registered stage-18 labels, kept "
        "verbatim from stages 34 to 40 so the stages stay comparable. Under the "
        "first heading they describe **the pairing at this capacity**: "
        "`keep_image_input` means the correctly-paired frame is materially "
        "better than a shuffled one when both are read by the wider branch. "
        "Under the second they have their usual meaning.",
        "",
        "**Content probe at width, correctly paired against shuffled** "
        "(material reading, the one to quote):",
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
        "**The wide arm, against the tabular baseline**:",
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
        "**Capacity check, wide against narrow (measured, not classified)**:",
        "",
        _summary(mt_a, n_tasks),
        "",
        headline,
        "",
        capacity_line,
        "",
        baseline_line,
        "",
        "## What this does and does not establish",
        "",
        establishes,
        "",
        precedence,
        "",
        "It does **not** establish that imagery cannot help in principle. One "
        "limit remains outside this stage:",
        "",
        "1. **Wavelength and field of view.** This stage varies the branch, "
        "not the imagery: full-disk 193 and 211 A block means at 64x64, as in "
        "stages 35 to 40. A different channel, a different instrument or a "
        "crop around the active region is a different input and is not tested "
        "here.",
        "",
        "The epoch budget is the second thing this stage does not vary: every "
        "arm ran the same "
        f"{design['max_epochs']}-epoch budget with patience "
        f"{design['patience']}, so a wide arm that stopped early is reported "
        "under the budget it was pre-registered with rather than re-run with "
        "more (DEC-060).",
        "",
        "## Reproduction",
        "",
    ]
    if repro.get("available"):
        for a in repro["arms"]:
            lines.append(
                f"* `{a['arm']}` lands within {a['max_abs_delta_mae']:.2e} of MAE "
                f"of stage 40's `{a['arm']}` arm over {a['n_matched']} matched "
                f"fits."
            )
        lines += [
            "",
            "The anchor was also checked before any fit was spent: `align_fc`'s "
            "index agrees with stage 38's `corrected_image_index` on every row "
            f"of every horizon ({repro.get('index_max_rows_differing', 0)} rows "
            "differ). So this build reproduces the previous one where the arms "
            "overlap, and `wide - wide_shuffle` is a pairing comparison rather "
            "than a re-run of an arm that had quietly drifted.",
        ]
    else:
        lines += [
            "",
            "The stage-40 anchors were not available to compare against, so the "
            "arms of this stage are not cross-checked against the previous "
            "build.",
        ]
    lines += [
        "",
        "Kernels run deterministically (`cudnn.deterministic`, "
        "`use_deterministic_algorithms(True, warn_only=True)`), as in stages 34 "
        "to 40. Both image caches are rebuilt from the raw FITS files when "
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


# ---------------------------------------------------------------------- main
def main() -> int:
    P = paths()
    ddir = P["processed"] / "v2"
    daily = P["processed"] / "aia_images_64.npz"
    six64 = P["processed"] / "aia_images_6h_64.npz"
    out = P["results"] / "exp_28_aia_capacity"
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 41 - AIA capacity probe: the content question with a wider "
          "convolutional branch (DEC-060)", flush=True)
    print("=" * 70, flush=True)

    for cache, roots, name, px in (
        (daily, {193: Path(P["aia_193"]), 211: Path(P["aia_211"])}, "daily", 64),
        (six64, {193: Path(P["aia_193_6h"]), 211: Path(P["aia_211_6h"])},
         "6-hourly 64 px", 64),
    ):
        if not cache.exists():
            print(f"[41] {name} cache missing; building it from "
                  f"{list(roots.values())}", flush=True)
            made = A.build_cache(roots, cache, pixels=px)
            print(f"[41] built {made['n_frames']} frames, cadence "
                  f"{made['cadence_hours']} h, {made['first']} -> {made['last']}, "
                  f"{made['shape']}, {made['bytes'] / 1e6:.1f} MB", flush=True)

    man = json.loads((ddir / "manifest_core.json").read_text(encoding="utf-8"))
    cols = list(man["feature_cols"])

    d_dates, _ = A.load_cache(daily)
    s_dates, s_images = A.load_cache(six64)
    print(f"[41] daily cache    : {len(d_dates)} frames {d_dates[0]} -> {d_dates[-1]}",
          flush=True)
    print(f"[41] 6-hourly cache : {len(s_dates)} frames {s_dates[0]} -> {s_dates[-1]} "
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
        print(f"[41] {name}: {len(df):,} rows, daily {float((v['idx_d'] >= 0).mean()):.4f}, "
              f"current {float((v['idx_now'] >= 0).mean()):.4f}", flush=True)

    # The row set of stages 35, 36, 37, 38, 39 and 40 exactly. Neither image
    # index takes part in this rule, so the population is fixed before any arm
    # is fitted and the anchors can be checked.
    keep = {k: np.flatnonzero((v["idx_d"] >= 0) & (v["idx_now"] >= 0))
            for k, v in splits.items()}
    n_kept = {k: int(len(v)) for k, v in keep.items()}
    n_dropped = {k: int(len(splits[k]["df"]) - len(keep[k])) for k in splits}
    print(f"[41] rows kept: {n_kept} (dropped {n_dropped})", flush=True)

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

    t_all = S40._ns(pd.concat([splits[k]["df"]["timestamp_utc"]
                               for k in ("train", "val", "test")], ignore_index=True))
    speed_all = np.concatenate([splits[k]["speed"]
                                for k in ("train", "val", "test")])
    tau_all = A.AU_KM / np.maximum(np.nan_to_num(speed_all, nan=400.0), 50.0) / 3600.0
    min_tau_h = float(tau_all.min())
    max_h = int(max(C.HORIZONS))
    causal_tau = bool(min_tau_h > max_h)
    print(f"[41] min tau {min_tau_h:.1f} h > max horizon {max_h} h -> "
          f"causal={causal_tau}", flush=True)
    if not causal_tau:
        raise SystemExit(
            f"[41] tau ({min_tau_h:.1f} h) does not exceed the {max_h} h horizon "
            "on every row, so t + h - tau would read a future frame")

    # ---- the index, one pass per horizon ---------------------------------
    idx_fc: dict[int, np.ndarray] = {}
    idx_shuf: dict[int, np.ndarray] = {}
    shuffle_stats: dict[str, dict] = {}
    max_inst_offset_h = -np.inf
    anchor_max_delta = 0
    anchor_checked = False
    fallbacks_by_h: dict[int, int] = {}
    # stage 40's position permutation, reused unchanged (DEC-060)
    orders = S40.position_permutation(kept_abs, SHUFFLE_SEED)
    m38 = S40._stage38_module()

    for h in C.HORIZONS:
        inst = S40.fc_instant(t_all, speed_all, float(h))
        # the instant actually read must never be later than the forecast time
        offset_h = (inst.astype("int64") - t_all.astype("int64")) / 3.6e12
        max_inst_offset_h = max(max_inst_offset_h, float(offset_h.max()))
        if offset_h.max() > 0.0:
            raise SystemExit(
                f"[41] h={h}: {int((offset_h > 0).sum())} rows read an instant "
                "after t - the alignment reads the future")

        raw = S40.instant_image_index(inst, s_dates)

        # A stage-38 cross-check on the anchor index, before any fit is spent:
        # `align_fc` must be stage 38's (and therefore stage 40's) `align_fc`,
        # element for element.
        ref = np.concatenate([
            m38.corrected_image_index(splits[k]["df"]["timestamp_utc"],
                                      splits[k]["speed"], s_dates, float(h))
            for k in ("train", "val", "test")])
        delta = int((ref != raw).sum())
        anchor_max_delta = max(anchor_max_delta, delta)
        anchor_checked = True
        if delta:
            raise SystemExit(f"[41] h={h}: {delta} rows differ from stage 38's "
                             "corrected index, so align_fc is not an anchor")

        # an instant with no frame inside the 7-day tolerance falls back to the
        # current instant, exactly as stages 38, 39 and 40 did; counted, not
        # absorbed
        idx_f = raw.copy()
        bad = (idx_f < 0) & kept_any
        idx_f[bad] = idx_now[bad]
        fallbacks_by_h[int(h)] = int(bad.sum())

        idx_s, st = S40.apply_permutation(idx_f, kept_abs, orders)
        # the shuffle arm must never read a frame the true arm does not read
        for name in ("train", "val", "test"):
            if not np.array_equal(np.sort(idx_s[kept_abs[name]]),
                                  np.sort(idx_f[kept_abs[name]])):
                raise SystemExit(f"[41] h={h}: the {name} split's frames differ "
                                 "between wide and wide_shuffle")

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
            raise SystemExit(f"[41] h={h}: the shuffle did not destroy the "
                             f"pairing (changed {s['changed_pct']:.4f} %)")
        print(f"[41] h={h:>2} h: shuffle changed {s['changed_pct']:.4f} % of "
              f"{s['rows']:,} kept rows ({s['fixed_points']} kept their own "
              f"frame), frames {s['unique_frames_true']} -> "
              f"{s['unique_frames_shuffled']}, multiset preserved", flush=True)

    total_fallbacks = int(sum(fallbacks_by_h.values()))
    n_index_values = int(kept_any.sum() * len(C.HORIZONS))
    print(f"[41] align_fc fallbacks {total_fallbacks} of {n_index_values:,} "
          f"index values ({100.0 * total_fallbacks / n_index_values:.4f} %); "
          f"max instant offset vs t {max_inst_offset_h:+.1f} h", flush=True)
    if not anchor_checked:
        raise SystemExit("[41] the stage-38 anchor index was never compared")

    S40._standardise_inplace(s_images, np.unique(idx_now[tr]))
    print(f"[41] tabular {x_tab.shape}, images {s_images.shape}", flush=True)

    # ---- the capacity design, measured off the instantiated models --------
    m_fc = _model_shape(ARMS_BY_KIND["align_fc"])
    m_wide = _model_shape(ARMS_BY_KIND["wide"])
    m_wshu = _model_shape(ARMS_BY_KIND["wide_shuffle"])
    if ARMS_BY_KIND["wide"] != ARMS_BY_KIND["wide_shuffle"]:
        raise SystemExit("[41] the two arms of the content probe must share a "
                         "model kind")
    if m_wide["total_params"] != m_wshu["total_params"]:
        raise SystemExit(
            f"[41] parameter counts differ ({m_wide['total_params']} vs "
            f"{m_wshu['total_params']}): the content probe would be a capacity "
            "comparison, which DEC-060 forbids")
    if m_wide["total_params"] == m_fc["total_params"]:
        raise SystemExit(
            "[41] the wide and narrow arms have the same parameter count, so "
            "the capacity probe would measure nothing")
    if m_wide["branch_params"] <= m_fc["branch_params"]:
        raise SystemExit("[41] the wide branch is not wider than the narrow one")
    print(f"[41] params: content-probe arms {m_wide['total_params']} "
          f"(branch {m_wide['branch_params']}, stride {m_wide['first_stride']}); "
          f"anchor {m_fc['total_params']} (branch {m_fc['branch_params']})",
          flush=True)
    print(f"[41] capacity ratio {m_wide['branch_params'] / m_fc['branch_params']:.2f}x "
          "in the branch", flush=True)

    # ---- the row set must not have moved relative to stages 35-40 ----------
    for prev_rel in ("exp_27_aia_content/aia_content.json",
                     "exp_26_aia_launch/aia_launch.json",
                     "exp_25_aia_association/aia_association.json"):
        prev = P["results"] / prev_rel
        if prev.exists():
            expect = json.loads(prev.read_text(encoding="utf-8"))["rows"]["kept"]
            if expect != n_kept:
                raise SystemExit(f"[41] row set {n_kept} != {prev_rel} {expect}")
            print(f"[41] row set matches {prev_rel}: {n_kept}", flush=True)
            break

    rows: list[dict] = []
    for_vs_tab: dict[str, dict] = {}
    for_vs_shuf: dict[str, dict] = {}
    for_vs_cap: dict[str, dict] = {}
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
                    if arm == "wide_shuffle":
                        idx = idx_s
                    elif arm in ("wide", "align_fc"):
                        idx = idx_f
                    else:
                        idx = idx_now
                    r = _fit_arm(arm, x_tab, y_res, cur, idx, tr, va, te,
                                 s_images, seed)
                    res[arm].append(r)
                    rows.append({"task": task, "param": param, "horizon_h": h,
                                 **{k: v for k, v in r.items()
                                    if k not in ("err", "pred", "y_true")}})
                    print(f"[41] {task:<24} {arm:<13} seed {seed} "
                          f"MAE {r['test_MAE']:.4f} R2 {r['test_R2']:+.4f} "
                          f"({r['epochs']} ep, {r['train_seconds']:.0f}s)", flush=True)

            # the content probe at width: `wide` is the better arm, so a negative
            # delta means the correctly-paired frame won
            c_shuf = S40._comparison(res, "wide_shuffle", "wide", param, h)
            c_tab = S40._comparison(res, "tabular", "wide", param, h)
            c_cap = S40._comparison(res, "align_fc", "wide", param, h)
            for_vs_shuf[task] = dict(c_shuf)
            for_vs_tab[task] = dict(c_tab)
            for_vs_cap[task] = dict(c_cap)

            per_task[task] = {
                "param": param, "horizon_h": h, "n_test": int(len(te)),
                "mae_tabular": float(np.mean([r["test_MAE"] for r in res["tabular"]])),
                "mae_align_fc": float(np.mean([r["test_MAE"] for r in res["align_fc"]])),
                "mae_wide": float(np.mean([r["test_MAE"] for r in res["wide"]])),
                "mae_wide_shuffle": float(np.mean(
                    [r["test_MAE"] for r in res["wide_shuffle"]])),
                "r2_tabular": float(np.mean([r["test_R2"] for r in res["tabular"]])),
                "r2_align_fc": float(np.mean([r["test_R2"] for r in res["align_fc"]])),
                "r2_wide": float(np.mean([r["test_R2"] for r in res["wide"]])),
                "r2_wide_shuffle": float(np.mean(
                    [r["test_R2"] for r in res["wide_shuffle"]])),
                "wide_vs_tabular": {k: c_tab[k] for k in
                                    ("delta_mae", "ci95", "significant",
                                     "favours")},
                "wide_vs_align_fc": {k: c_cap[k] for k in
                                     ("delta_mae", "ci95", "significant",
                                      "favours")},
                "wide_vs_wide_shuffle": {k: c_shuf[k] for k in
                                         ("delta_mae", "ci95", "significant",
                                          "favours")},
                "epochs": {a: float(np.mean([r["epochs"] for r in res[a]]))
                           for a in ARMS},
            }
            pt = per_task[task]
            print(f"[41] {task:<24} tab {pt['mae_tabular']:.4f} | fc "
                  f"{pt['mae_align_fc']:.4f} | wide {pt['mae_wide']:.4f} | shu "
                  f"{pt['mae_wide_shuffle']:.4f} || wide-tab "
                  f"{c_tab['delta_mae']:+.4f} ({c_tab['favours']}) | wide-fc "
                  f"{c_cap['delta_mae']:+.4f} | wide-shu "
                  f"{c_shuf['delta_mae']:+.4f} ({c_shuf['favours']})",
                  flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(out / "aia_capacity.csv", index=False)

    # Stage 40's `tabular` and `align_fc` arms are this stage's anchors: same
    # rows, same frames, same standardisation, same code path. Measuring the
    # agreement is what makes `wide - wide_shuffle` a pairing comparison rather
    # than a re-run of arms that had quietly drifted.
    repro: dict = {"available": False, "arms": [], "n_matched": 0,
                   "max_abs_delta_mae": None}
    prev = P["results"] / "exp_27_aia_content" / "aia_content.csv"
    if prev.exists():
        old = pd.read_csv(prev)
        for arm in ("tabular", "align_fc"):
            o = old[old["arm"] == arm][["task", "seed", "test_MAE"]]
            n = table[table["arm"] == arm][["task", "seed", "test_MAE"]]
            merged = n.merge(o, on=["task", "seed"], suffixes=("_now", "_stage40"))
            delta = (merged["test_MAE_now"] - merged["test_MAE_stage40"]).abs()
            entry = {"arm": arm, "vs": f"stage-40 {arm}",
                     "n_matched": int(len(merged)),
                     "max_abs_delta_mae": float(delta.max()) if len(delta) else None,
                     "median_abs_delta_mae": float(delta.median()) if len(delta) else None}
            repro["arms"].append(entry)
            if len(merged):
                print(f"[41] {arm} arm vs stage-40 {arm}: {len(merged)} matched "
                      f"fits, max |dMAE| {entry['max_abs_delta_mae']:.2e}", flush=True)
        repro["n_matched"] = int(sum(a["n_matched"] for a in repro["arms"]))
        mx = [a["max_abs_delta_mae"] for a in repro["arms"]
              if a["max_abs_delta_mae"] is not None]
        repro["max_abs_delta_mae"] = float(max(mx)) if mx else None
        repro["source"] = str(prev.relative_to(ROOT))
        repro["index_max_rows_differing"] = int(anchor_max_delta)
        repro["available"] = bool(repro["arms"]) and all(
            a["n_matched"] == 40 for a in repro["arms"])

    cmp_shuf = A.classify(for_vs_shuf, FLOOR_PCT, better="wide",
                          base="wide_shuffle")
    cmp_tab = A.classify(for_vs_tab, FLOOR_PCT, better="wide", base="tabular")
    # measured, never classified (DEC-060): `classify` does the counting so the
    # numbers cannot disagree with the two classified comparisons, and only its
    # materiality block is kept
    cmp_cap = _not_classified(for_vs_cap, "wide", "align_fc")
    mt_c, mt_t, mt_a = (cmp_shuf["materiality"], cmp_tab["materiality"],
                        cmp_cap["materiality"])
    print(f"[41] wide vs wide_shuffle: {mt_c['n_wins']} material win(s), "
          f"{mt_c['n_losses']} material loss(es)", flush=True)
    print(f"[41] wide vs align_fc (capacity, not classified): {mt_a['n_wins']} "
          f"material win(s), {mt_a['n_losses']} material loss(es)", flush=True)
    print(f"[41] wide vs tabular: {mt_t['n_wins']} material win(s), "
          f"{mt_t['n_losses']} material loss(es)", flush=True)
    for tag, blk in (("wide_shuffle", cmp_shuf), ("tabular", cmp_tab)):
        print(f"[41] vs {tag} verdicts: " + ", ".join(
            f"{LABEL.get(p, p)} {v['verdict_material']} "
            f"({v['material_wins']}w/{v['material_losses']}l)"
            for p, v in _verdicts(blk).items()), flush=True)
    for task, pt in per_task.items():
        pt["pct_vs_shuffle"] = for_vs_shuf[task]["pct_delta"]
        pt["material_vs_shuffle"] = for_vs_shuf[task]["material"]
        pt["pct_vs_tabular"] = for_vs_tab[task]["pct_delta"]
        pt["material_vs_tabular"] = for_vs_tab[task]["material"]
        pt["pct_vs_align_fc"] = for_vs_cap[task]["pct_delta"]
        pt["material_vs_align_fc"] = for_vs_cap[task]["material"]

    fixed_total = int(sum(v["fixed_points"] for v in shuffle_stats.values()))
    changed_min = min(v["changed_pct"] for v in shuffle_stats.values())
    multiset_ok = all(v["multiset_preserved"] for v in shuffle_stats.values())

    doc = {
        "stage": 41,
        "decision": "DEC-060",
        "design": {
            "question": ("stage 40 left capacity as the first limit outside its "
                         "own stage: the branch is stage 38's, so a content "
                         "signal too weak for that encoder would appear as no "
                         "signal at all; does a wider branch change the content "
                         "verdict?"),
            "arms": {
                "tabular": "64 features, no imagery",
                "align_fc": ("fusion, frame at t + h - 1 AU/v(t); stage 40's "
                             "arm, reproduced here as an anchor"),
                "wide": ("fusion_wide, the same frames and alignment through a "
                         "wider branch"),
                "wide_shuffle": ("fusion_wide, the same frames wide reads, with "
                                 "the row-to-frame pairing permuted within each "
                                 "split"),
            },
            "row_rule": ("a row is kept if a daily frame and a current-alignment "
                         "frame both exist, which is exactly the row set of "
                         "stages 35 to 40; neither image index takes part in "
                         "the rule"),
            "target": ("all arms predict the residual y - current value and add "
                       "it back before scoring, as stages 14 and 34-40 do"),
            "seeds": list(SEEDS), "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
            "batch": BATCH, "lr": LR,
            "floor_pct": FLOOR_PCT,
            "align_fc": m_fc, "wide": m_wide, "wide_shuffle_model": m_wshu,
            "capacity_ratio_branch": (m_wide["branch_params"]
                                     / m_fc["branch_params"]),
            "capacity_ratio_total": (m_wide["total_params"]
                                     / m_fc["total_params"]),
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
                "reused_from_stage_40": True,
                "multiset_preserved": multiset_ok,
                "fixed_points_total": fixed_total,
                "changed_pct_min": changed_min,
                "min_changed_pct_threshold": MIN_CHANGED_PCT,
            },
            "standardisation": ("z-score from align_fc's own training frames - "
                                "the transform stages 38, 39 and 40 used - so "
                                "align_fc reproduces stage 40 and all three "
                                "image arms share it"),
            "comparisons": {
                "wide_vs_wide_shuffle": ("does the correctly-paired frame beat "
                                         "a shuffled one when the branch is "
                                         "wider? the content probe at width, "
                                         "and the decisive one"),
                "wide_vs_tabular": ("the standing image-against-baseline "
                                    "comparison at this capacity"),
                "wide_vs_align_fc": ("the manipulation check on capacity; "
                                     "measured with the same floor but not "
                                     "classified, because both arms already "
                                     "have imagery"),
            },
            "precedence": ("the verdict on imagery as a direct input comes from "
                           "the content probe alone, because only that pair "
                           "holds capacity fixed; a wide-vs-tabular win counts "
                           "as row-level imagery only if the content probe also "
                           "keeps, and is otherwise attributed to the extra "
                           "parameters or to the frames' marginal distribution"),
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
        "wide_vs_wide_shuffle": cmp_shuf,
        "wide_vs_tabular": cmp_tab,
        "wide_vs_align_fc": cmp_cap,
        "compute": {
            "device": table["device"].iloc[0],
            "fits": int(len(table)),
            "total_train_seconds": float(table["train_seconds"].sum()),
            "median_epochs": {a: float(table[table["arm"] == a]["epochs"].median())
                              for a in ARMS},
        },
    }
    A.write_json(out / "aia_capacity.json", doc)
    _write_report(doc, P["reports"] / "AIA_IMAGE_CAPACITY.md")
    print(f"[41] wrote {out / 'aia_capacity.json'}", flush=True)
    print(f"[41] wrote {P['reports'] / 'AIA_IMAGE_CAPACITY.md'}", flush=True)
    print("STAGE 41 OK", flush=True)
    return 0


def _model_shape(kind: str) -> dict:
    """Parameter count and first-convolution geometry, read off the network.

    The stage's central design claim is that the two arms of the content probe
    differ only in which row reads which frame, and that the wide arm differs
    from the anchor only in branch capacity. Both are measured from the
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


if __name__ == "__main__":
    raise SystemExit(main())
