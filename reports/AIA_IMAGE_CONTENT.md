# AIA content probe: does the frame's content carry usable signal (DEC-058)

Stages 34 to 39 rejected AIA imagery as a direct model input at daily cadence, at 6-hourly cadence, with a three-frame window, at 128x128 resolution, with the frame centred on the forecast horizon and with the frame taken at an observed CME launch. Every one of them kept the same thing fixed: **the row reads the frame that belongs to it.** Stage 39's report therefore closes on an inference - that full-disk 193 and 211 A block means may carry no usable signal for L1 solar wind at 1-24 h - and says so itself, as a claim about the features rather than about the architecture.

This stage measures it with a shuffle control: the same frames, the same rows, the same network, only the pairing destroyed.

## Design

Three arms on one row set:

* `tabular` - the 64 tabular features, no imagery;
* `align_fc` - `fusion`, one frame at `t + h - 1 AU/v(t)`: stage 39's arm, reproduced here as an anchor;
* `shuffle` - `fusion`, **the same frames** `align_fc` reads, with the row-to-frame pairing permuted within each split.

Both image arms use the same `fusion` kind, so the parameter count is identical by construction (63,121 in both, of which 38,288 in the branch) and the stage aborts if that stops being true. The z-score is the transform stages 38 and 39 used, so `align_fc` reproduces stage 39 and both arms are scored against identical statistics. Rows are stages 35 to 39's exactly (57,969 train / 26,280 val / 52,839 test), and neither image index takes part in the keep rule.

**The permutation is fixed before the run and asserted at run time.** Seed `40`, drawn **once per split** over the kept rows of that split only, so no frame crosses a split boundary and each split's frame distribution is unchanged; the same position permutation is applied to every horizon and reused for both model seeds, so no horizon and no seed gets a luckier draw. The stage aborts if a split's frame multiset changes or if fewer than 99 % of rows actually move; the observed minimum across horizons is 99.9745 %. 150 rows across all horizons keep their own frame by coincidence - what a random permutation of this size produces, counted rather than assumed away.

The alignment itself is causal and asserted: min tau 38.1 h against a 24 h horizon, max instant offset -14.1 h, and 25 of 685,440 index values (0.0036 %) found no frame inside the 7-day tolerance and fell back to the current instant, counted rather than absorbed.

## What the shuffle actually does

| Horizon | Rows permuted | Fixed points | Rows changed | Frames (true) | Frames (shuffled) | Multiset preserved |
|---|---|---|---|---|---|---|
| +1 h | 137,088 | 35 | 99.9745 % | 21346 | 21346 | yes |
| +3 h | 137,088 | 30 | 99.9781 % | 21347 | 21347 | yes |
| +6 h | 137,088 | 28 | 99.9796 % | 21388 | 21388 | yes |
| +12 h | 137,088 | 28 | 99.9796 % | 21384 | 21384 | yes |
| +24 h | 137,088 | 29 | 99.9788 % | 21375 | 21375 | yes |

The two image arms therefore see **the same frames in the same split**; only which row reads which of them differs. That is what makes `align_fc - shuffle` a statement about the pairing and nothing else.

## The two comparisons

**Content probe** (0.5 % floor) asks whether the correctly-paired frame beats a shuffled one, holding rows, frames, seeds, branch, head and parameter count fixed. This is the decisive comparison.

**Against the tabular baseline** (0.5 % floor) is the standing image-against-baseline measurement, taken in this run so that all three arms appear under the same pre-registered labels. Because `tabular` and `align_fc` are stage 39's arms unchanged, it reproduces the previous measurement by construction - the reproduction section below says how exactly.

`shuffle - tabular` is deliberately **not** classified a third time: it is exactly the difference of the two deltas above, and a third classification would be a third chance to find something.

## Result

**Content probe:** 0 of 20 tasks improve by a material amount for the correctly-paired arm and 6 degrade, where material means |delta MAE| >= 0.5 % of the shuffled arm's MAE. the shuffled arm is lower on MAE at the median task.

**Against the tabular baseline:** 0 of 20 tasks improve materially and 7 degrade; tabular is lower on MAE at the median task.

| Task | MAE tabular | MAE paired | MAE shuffled | R2 tabular | R2 paired | R2 shuffled | paired - tabular | paired - shuffled | Favours vs tabular | Favours vs shuffled |
|---|---|---|---|---|---|---|---|---|---|---|
| \|B\| +1 h | 0.4981 | 0.4979 | 0.4978 | 0.9225 | 0.9226 | 0.9226 | -0.0002 | +0.0000 | neither | shuffle |
| \|B\| +3 h | 0.9326 | 0.9332 | 0.9336 | 0.7499 | 0.7501 | 0.7499 | +0.0006 | -0.0004 | neither | neither |
| \|B\| +6 h | 1.3116 | 1.3200 | 1.3147 | 0.5285 | 0.5287 | 0.5281 | +0.0084 | +0.0053 | tabular | shuffle |
| \|B\| +12 h | 1.7860 | 1.8045 | 1.7977 | 0.1479 | 0.1452 | 0.1485 | +0.0185 | +0.0068 | tabular | shuffle |
| \|B\| +24 h | 2.3414 | 2.3802 | 2.3307 | -0.3371 | -0.3448 | -0.3325 | +0.0388 | +0.0495 | tabular | shuffle |
| Bz +1 h | 1.5151 | 1.5149 | 1.5150 | 0.4810 | 0.4810 | 0.4810 | -0.0002 | -0.0000 | align_fc | neither |
| Bz +3 h | 2.2695 | 2.2691 | 2.2691 | -0.0949 | -0.0947 | -0.0946 | -0.0004 | -0.0000 | align_fc | neither |
| Bz +6 h | 2.6563 | 2.6571 | 2.6566 | -0.4389 | -0.4395 | -0.4390 | +0.0007 | +0.0005 | tabular | shuffle |
| Bz +12 h | 2.9771 | 2.9778 | 2.9775 | -0.8083 | -0.8091 | -0.8092 | +0.0007 | +0.0003 | tabular | neither |
| Bz +24 h | 3.1203 | 3.1204 | 3.1206 | -0.9387 | -0.9388 | -0.9386 | +0.0001 | -0.0002 | neither | neither |
| Vsw +1 h | 8.5360 | 8.5245 | 8.4934 | 0.9807 | 0.9808 | 0.9808 | -0.0115 | +0.0310 | align_fc | shuffle |
| Vsw +3 h | 14.9969 | 15.3228 | 15.0106 | 0.9424 | 0.9404 | 0.9419 | +0.3260 | +0.3123 | tabular | shuffle |
| Vsw +6 h | 21.5921 | 22.8263 | 21.6140 | 0.8815 | 0.8727 | 0.8816 | +1.2342 | +1.2123 | tabular | shuffle |
| Vsw +12 h | 32.0214 | 33.9962 | 32.3951 | 0.7496 | 0.7313 | 0.7526 | +1.9747 | +1.6011 | tabular | shuffle |
| Vsw +24 h | 47.4478 | 49.9483 | 47.4964 | 0.5019 | 0.4719 | 0.4893 | +2.5005 | +2.4519 | tabular | shuffle |
| Np +1 h | 0.8763 | 0.8760 | 0.8758 | 0.8484 | 0.8484 | 0.8484 | -0.0004 | +0.0001 | align_fc | shuffle |
| Np +3 h | 1.6604 | 1.6570 | 1.6590 | 0.5400 | 0.5400 | 0.5401 | -0.0033 | -0.0020 | align_fc | align_fc |
| Np +6 h | 2.2899 | 2.2978 | 2.2946 | 0.2450 | 0.2447 | 0.2443 | +0.0080 | +0.0032 | tabular | shuffle |
| Np +12 h | 3.0012 | 2.9981 | 2.9984 | -0.0980 | -0.0957 | -0.0997 | -0.0031 | -0.0003 | neither | neither |
| Np +24 h | 3.7425 | 3.7550 | 3.7269 | -0.5197 | -0.5171 | -0.5048 | +0.0125 | +0.0281 | tabular | shuffle |

### The two pre-registered comparisons, summarised

| Comparison | Floor | Material wins | Material losses | Median delta MAE | Kept for |
|---|---|---|---|---|---|
| `align_fc` vs `shuffle` (content probe) | 0.5 % | 0 | 6 | +0.0032 | - |
| `align_fc` vs `tabular` | 0.5 % | 0 | 7 | +0.0007 | - |

## Verdict

The verdict names below are the pre-registered stage-18 labels, kept verbatim from stages 34 to 39 so the stages stay comparable. Under the first heading they describe **the pairing**: `keep_image_input` means the correctly-paired frame is materially better than a shuffled one. Under the second they have their usual meaning.

**Content probe, correctly paired against shuffled** (material reading, the one to quote):

* **|B|** - `no_material_effect` (0 material win(s), 1 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `reject_image_input` (0 material win(s), 4 material loss(es) of 5 horizons)
* **Np** - `no_material_effect` (0 material win(s), 1 material loss(es) of 5 horizons)

Across all 20 tasks: **0 material wins, 6 material losses**; largest loss +5.61 % of MAE.

**The correctly-paired arm, against the tabular baseline**:

* **|B|** - `reject_image_input` (0 material win(s), 3 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `reject_image_input` (0 material win(s), 4 material loss(es) of 5 horizons)
* **Np** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)

Across all 20 tasks: **0 material wins, 7 material losses**; largest loss +6.17 % of MAE.

So destroying the pairing helps, which is the opposite of usable signal: with rows, frames, branch and seeds held fixed the correctly-paired frame is materially worse than a shuffled one on 6 of 20 tasks and better on 0, and the pre-registered rule rejects Vsw. Whatever the branch reads out of these frames, reading it at the right row is not what turns it into skill, so stage 39's last inference stands as a measurement. Against the tabular baseline the same arm wins 0 and loses 7, rejected for \|B\|, Vsw.

## What this does and does not establish

It establishes that **the pairing is not where the signal is**: with rows, frames, branch and seeds held fixed, giving the branch a frame from the wrong row is materially better on 6 of 20 tasks and worse on 0, so the correct pairing is not what the model is using. Combined with stages 34 to 39 - cadence, window, resolution, centring and launch time each tested and each leaving the input rejected - the evidence now points at the input itself: full-disk 193 and 211 A block means carry no usable signal for these targets at these horizons.

It does **not** establish that imagery cannot help in principle. Two limits remain outside this stage:

1. **Capacity.** The branch is stage 38's, at 38,288 parameters by construction. A content signal too weak for this encoder to read would show up here as no signal at all; a larger branch is a separate experiment with its own parameter count and cannot be an equal-capacity ablation.
2. **Wavelength and field of view.** This stage varies the pairing, not the imagery: full-disk 193 and 211 A block means at 64x64, as in stages 35 to 39. A different channel, a different instrument or a crop around the active region is a different input and is not tested here.

## Reproduction

* `tabular` lands within 7.11e-15 of MAE of stage 39's `tabular` arm over 40 matched fits.
* `align_fc` lands within 3.55e-15 of MAE of stage 39's `align_fc` arm over 40 matched fits.

The anchor was also checked before any fit was spent: `align_fc`'s index agrees with stage 38's `corrected_image_index` on every row of every horizon (0 rows differ). So this build reproduces the previous one where the arms overlap, and `align_fc - shuffle` is a pairing comparison rather than a re-run of an arm that had quietly drifted.

Kernels run deterministically (`cudnn.deterministic`, `use_deterministic_algorithms(True, warn_only=True)`), as in stages 34 to 39. Both image caches are rebuilt from the raw FITS files when absent and are not committed; they are derived data, not evidence.

## Compute

120 fits, 40.6 min of training, device `cuda`. Median epochs per arm: tabular 10, align_fc 7, shuffle 12. 52,839 test rows per task feed the bootstrap.
