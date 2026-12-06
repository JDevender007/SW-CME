# AIA capacity probe: does a wider branch change the content verdict (DEC-060)

Stage 40 kept every frame and destroyed only the row-to-frame pairing, and found that destroying it *helps* - so the pairing is not where the signal is. Its report then closed by naming two limits it had not touched, capacity first: the branch is stage 38's, at 38,288 parameters, and a content signal too weak for that encoder would appear as no signal at all. DEC-058 rejected a larger branch *for that stage* because capacity is not content. This stage takes that rejected alternative as its own experiment.

## Design

Four arms on one row set:

* `tabular` - the 64 tabular features, no imagery;
* `align_fc` - `fusion`, one frame at `t + h - 1 AU/v(t)`: stage 40's arm, reproduced here as an anchor;
* `wide` - `fusion_wide`, **the same frames** and the same alignment, through a branch 3.95x wider;
* `wide_shuffle` - `fusion_wide`, the same frames `wide` reads, with the row-to-frame pairing permuted within each split.

`fusion_wide` keeps the two convolutions, the kernel sizes, the strides and the pooling exactly as they are, and changes only the channel counts (32/64 instead of 16/32) and the embedding width (128 instead of 64):

| | Branch parameters | Total parameters | First convolution |
|---|---|---|---|
| `align_fc` (`fusion`) | 38,288 | 63,121 | 16 filters, kernel 5, stride 2 |
| `wide` / `wide_shuffle` (`fusion_wide`) | 151,328 | 184,353 | 32 filters, kernel 5, stride 2 |

The head keeps its depth and widths (128 - 64 - 1) and widens only in the first layer, because the embedding it absorbs does - so the *branch* is the thing that changed, which is what makes `wide - align_fc` a capacity measurement rather than a re-architecture.

**The stage aborts rather than compares if the design is not what DEC-060 pre-registered.** `wide` and `wide_shuffle` must have identical parameter counts (184,353 in both, of which 151,328 in the branch), or the content probe would be a capacity comparison; `wide` and `align_fc` must **differ**, or the capacity probe would measure nothing. The kind is registered in `MODEL_KINDS`, from which `IMAGE_KINDS` is derived, so a kind that forgot to feed pixels raises before a fit is spent instead of training blind.

Every arm shares one epoch budget, batch size, learning rate and standardisation (30 epochs, patience 5, batch 512, lr 0.001), and the z-score is the transform stages 38, 39 and 40 used, so `align_fc` reproduces stage 40 and all three image arms are scored against identical statistics. Rows are stages 35 to 40's exactly (57,969 train / 26,280 val / 52,839 test), and neither image index takes part in the keep rule.

**The permutation is stage 40's, reused unchanged.** Seed 40, drawn once per split over the kept rows of that split only, so no frame crosses a split boundary; the same position permutation is applied to every horizon and reused for both model seeds. The stage aborts if a split's frame multiset changes or if fewer than 99 % of rows actually move; the observed minimum across horizons is 99.9745 %. 150 rows across all horizons keep their own frame by coincidence, counted rather than assumed away.

The alignment itself is causal and asserted: min tau 38.1 h against a 24 h horizon, max instant offset -14.1 h, and 25 of 685,440 index values (0.0036 %) found no frame inside the 7-day tolerance and fell back to the current instant, counted rather than absorbed.

## What the shuffle actually does

| Horizon | Rows permuted | Fixed points | Rows changed | Frames (true) | Frames (shuffled) | Multiset preserved |
|---|---|---|---|---|---|---|
| +1 h | 137,088 | 35 | 99.9745 % | 21346 | 21346 | yes |
| +3 h | 137,088 | 30 | 99.9781 % | 21347 | 21347 | yes |
| +6 h | 137,088 | 28 | 99.9796 % | 21388 | 21388 | yes |
| +12 h | 137,088 | 28 | 99.9796 % | 21384 | 21384 | yes |
| +24 h | 137,088 | 29 | 99.9788 % | 21375 | 21375 | yes |

`wide` and `wide_shuffle` therefore see **the same frames in the same split** and have **the same parameter count**; only which row reads which frame differs. That is what makes `wide - wide_shuffle` a statement about the pairing and nothing else.

## The three comparisons

**Content probe at width** (0.5 % floor) asks whether the correctly-paired frame beats a shuffled one with the branch 3.95x wider, holding rows, frames, alignment, seeds, head and parameter count fixed. This is the decisive comparison, because it is the only pair whose capacity is identical by construction.

**Against the tabular baseline** (0.5 % floor) is the standing image-against-baseline measurement at this capacity.

**Capacity check** (0.5 % floor) compares `wide` against `align_fc`, which is stage 40's arm. It is measured with the same bootstrap and the same materiality floor but is **not classified**: both arms already have imagery, so the stage-18 `keep_image_input` / `reject_image_input` labels would mean something else under that heading (DEC-060).

`wide_shuffle - tabular` is deliberately **not** classified a third time: it is exactly the difference of the two deltas above, and a third classification would be a third chance to find something.

## Result

**Content probe at width:** 1 of 20 tasks improve by a material amount for the correctly-paired arm and 11 degrade, where material means |delta MAE| >= 0.5 % of the shuffled arm's MAE. the shuffled arm is lower on MAE at the median task.

**Capacity check:** 1 of 20 tasks improve materially for the wider branch and 5 degrade; the narrow arm is lower on MAE at the median task.

**Against the tabular baseline:** 0 of 20 tasks improve materially and 9 degrade; tabular is lower on MAE at the median task.

| Task | MAE tabular | MAE align_fc | MAE wide | MAE wide shuffled | wide - tabular | wide - align_fc | wide - shuffled | Favours vs tabular | Favours vs shuffled |
|---|---|---|---|---|---|---|---|---|---|
| \|B\| +1 h | 0.4981 | 0.4979 | 0.4980 | 0.4980 | -0.0001 | +0.0001 | -0.0001 | wide | neither |
| \|B\| +3 h | 0.9326 | 0.9332 | 0.9382 | 0.9332 | +0.0055 | +0.0050 | +0.0050 | tabular | wide_shuffle |
| \|B\| +6 h | 1.3116 | 1.3200 | 1.3235 | 1.3143 | +0.0118 | +0.0035 | +0.0091 | tabular | wide_shuffle |
| \|B\| +12 h | 1.7860 | 1.8045 | 1.8210 | 1.7883 | +0.0350 | +0.0165 | +0.0327 | tabular | wide_shuffle |
| \|B\| +24 h | 2.3414 | 2.3802 | 2.3885 | 2.3531 | +0.0471 | +0.0083 | +0.0354 | tabular | wide_shuffle |
| Bz +1 h | 1.5151 | 1.5149 | 1.5150 | 1.5150 | -0.0001 | +0.0001 | +0.0000 | wide | neither |
| Bz +3 h | 2.2695 | 2.2691 | 2.2692 | 2.2693 | -0.0002 | +0.0002 | -0.0000 | neither | neither |
| Bz +6 h | 2.6563 | 2.6571 | 2.6568 | 2.6571 | +0.0005 | -0.0003 | -0.0003 | tabular | neither |
| Bz +12 h | 2.9771 | 2.9778 | 2.9773 | 2.9776 | +0.0002 | -0.0005 | -0.0002 | neither | neither |
| Bz +24 h | 3.1203 | 3.1204 | 3.1207 | 3.1203 | +0.0004 | +0.0003 | +0.0004 | neither | neither |
| Vsw +1 h | 8.5360 | 8.5245 | 8.5244 | 8.4431 | -0.0115 | -0.0000 | +0.0813 | wide | wide_shuffle |
| Vsw +3 h | 14.9969 | 15.3228 | 15.2998 | 14.9460 | +0.3029 | -0.0231 | +0.3538 | tabular | wide_shuffle |
| Vsw +6 h | 21.5921 | 22.8263 | 22.5095 | 21.6363 | +0.9174 | -0.3168 | +0.8732 | tabular | wide_shuffle |
| Vsw +12 h | 32.0214 | 33.9962 | 34.6012 | 32.0675 | +2.5798 | +0.6051 | +2.5337 | tabular | wide_shuffle |
| Vsw +24 h | 47.4478 | 49.9483 | 50.7913 | 47.2687 | +3.3435 | +0.8430 | +3.5226 | tabular | wide_shuffle |
| Np +1 h | 0.8763 | 0.8760 | 0.8762 | 0.8754 | -0.0002 | +0.0002 | +0.0008 | neither | wide_shuffle |
| Np +3 h | 1.6604 | 1.6570 | 1.6592 | 1.6571 | -0.0012 | +0.0022 | +0.0020 | wide | wide_shuffle |
| Np +6 h | 2.2899 | 2.2978 | 2.2885 | 2.3034 | -0.0013 | -0.0093 | -0.0149 | neither | wide |
| Np +12 h | 3.0012 | 2.9981 | 3.0096 | 2.9881 | +0.0084 | +0.0115 | +0.0215 | tabular | wide_shuffle |
| Np +24 h | 3.7425 | 3.7550 | 3.7787 | 3.7289 | +0.0362 | +0.0237 | +0.0498 | tabular | wide_shuffle |

| Task | R2 tabular | R2 align_fc | R2 wide | R2 wide shuffled |
|---|---|---|---|---|
| \|B\| +1 h | 0.9225 | 0.9226 | 0.9225 | 0.9225 |
| \|B\| +3 h | 0.7499 | 0.7501 | 0.7483 | 0.7502 |
| \|B\| +6 h | 0.5285 | 0.5287 | 0.5279 | 0.5284 |
| \|B\| +12 h | 0.1479 | 0.1452 | 0.1416 | 0.1503 |
| \|B\| +24 h | -0.3371 | -0.3448 | -0.3476 | -0.3334 |
| Bz +1 h | 0.4810 | 0.4810 | 0.4810 | 0.4810 |
| Bz +3 h | -0.0949 | -0.0947 | -0.0948 | -0.0947 |
| Bz +6 h | -0.4389 | -0.4395 | -0.4391 | -0.4391 |
| Bz +12 h | -0.8083 | -0.8091 | -0.8085 | -0.8090 |
| Bz +24 h | -0.9387 | -0.9388 | -0.9386 | -0.9387 |
| Vsw +1 h | 0.9807 | 0.9808 | 0.9808 | 0.9810 |
| Vsw +3 h | 0.9424 | 0.9404 | 0.9402 | 0.9421 |
| Vsw +6 h | 0.8815 | 0.8727 | 0.8751 | 0.8822 |
| Vsw +12 h | 0.7496 | 0.7313 | 0.7337 | 0.7513 |
| Vsw +24 h | 0.5019 | 0.4719 | 0.4566 | 0.5060 |
| Np +1 h | 0.8484 | 0.8484 | 0.8484 | 0.8484 |
| Np +3 h | 0.5400 | 0.5400 | 0.5401 | 0.5401 |
| Np +6 h | 0.2450 | 0.2447 | 0.2444 | 0.2444 |
| Np +12 h | -0.0980 | -0.0957 | -0.0958 | -0.0953 |
| Np +24 h | -0.5197 | -0.5171 | -0.5195 | -0.4992 |

### The three comparisons, summarised

| Comparison | Classified | Floor | Material wins | Material losses | Median delta MAE | Kept for |
|---|---|---|---|---|---|---|
| `wide` vs `wide_shuffle` (content probe, decisive) | yes | 0.5 % | 1 | 11 | +0.0091 | - |
| `wide` vs `tabular` | yes | 0.5 % | 0 | 9 | +0.0055 | - |
| `wide` vs `align_fc` (capacity check) | no | 0.5 % | 1 | 5 | +0.0003 | - |

## Verdict

The verdict names below are the pre-registered stage-18 labels, kept verbatim from stages 34 to 40 so the stages stay comparable. Under the first heading they describe **the pairing at this capacity**: `keep_image_input` means the correctly-paired frame is materially better than a shuffled one when both are read by the wider branch. Under the second they have their usual meaning.

**Content probe at width, correctly paired against shuffled** (material reading, the one to quote):

* **|B|** - `reject_image_input` (0 material win(s), 4 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `reject_image_input` (0 material win(s), 5 material loss(es) of 5 horizons)
* **Np** - `reject_image_input` (1 material win(s), 2 material loss(es) of 5 horizons)

Across all 20 tasks: **1 material wins, 11 material losses**; largest loss +7.90 % of MAE.

**The wide arm, against the tabular baseline**:

* **|B|** - `reject_image_input` (0 material win(s), 4 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `reject_image_input` (0 material win(s), 4 material loss(es) of 5 horizons)
* **Np** - `no_material_effect` (0 material win(s), 1 material loss(es) of 5 horizons)

Across all 20 tasks: **0 material wins, 9 material losses**; largest loss +8.06 % of MAE.

**Capacity check, wide against narrow (measured, not classified)**:

Across all 20 tasks: **1 material wins, 5 material losses**; largest loss +1.78 % of MAE.

So a wider branch does not rescue the content either: with rows, frames, alignment, seeds and capacity held fixed between its two arms, giving the branch the wrong frame is materially better on 11 of 20 tasks and worse on 1, and the pre-registered rule rejects \|B\|, Vsw, Np. Capacity is therefore not the binding limit: the encoder had room to read these frames, and reading them at the right row still does not help.

The capacity check itself splits: the 3.95x wider branch is materially better on 1 of 20 tasks and materially worse on 5, so more capacity is not uniformly an improvement.

Against the tabular baseline the wide arm is materially better on 0 of 20 tasks and worse on 9, which it rejects for \|B\|, Vsw.

## What this does and does not establish

It establishes that **capacity is not where the signal is**: with rows, frames, alignment and seeds held fixed, a branch 3.95x wider still reads the wrong frame better than the right one on 11 of 20 tasks and worse on 1. The encoder had the room, so stage 40's conclusion stands for a reason that is now measured rather than assumed - and combined with stages 34 to 40, the evidence points at the input itself: full-disk 193 and 211 A block means carry no usable signal for these targets at these horizons.

Neither classified comparison keeps, so under DEC-060's precedence rule the image input stays rejected and capacity is recorded as the explanation that has now been tested rather than assumed.

It does **not** establish that imagery cannot help in principle. One limit remains outside this stage:

1. **Wavelength and field of view.** This stage varies the branch, not the imagery: full-disk 193 and 211 A block means at 64x64, as in stages 35 to 40. A different channel, a different instrument or a crop around the active region is a different input and is not tested here.

The epoch budget is the second thing this stage does not vary: every arm ran the same 30-epoch budget with patience 5, so a wide arm that stopped early is reported under the budget it was pre-registered with rather than re-run with more (DEC-060).

## Reproduction

* `tabular` lands within 7.11e-15 of MAE of stage 40's `tabular` arm over 40 matched fits.
* `align_fc` lands within 3.55e-15 of MAE of stage 40's `align_fc` arm over 40 matched fits.

The anchor was also checked before any fit was spent: `align_fc`'s index agrees with stage 38's `corrected_image_index` on every row of every horizon (0 rows differ). So this build reproduces the previous one where the arms overlap, and `wide - wide_shuffle` is a pairing comparison rather than a re-run of an arm that had quietly drifted.

Kernels run deterministically (`cudnn.deterministic`, `use_deterministic_algorithms(True, warn_only=True)`), as in stages 34 to 40. Both image caches are rebuilt from the raw FITS files when absent and are not committed; they are derived data, not evidence.

## Compute

160 fits, 68.4 min of training, device `cuda`. Median epochs per arm: tabular 10, align_fc 7, wide 8, wide_shuffle 11. 52,839 test rows per task feed the bootstrap.
