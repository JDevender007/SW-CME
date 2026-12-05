# AIA temporal window: one frame vs 3 (DEC-050)

Stages 34 and 35 rejected AIA imagery as a direct model input at daily and at 6-hourly cadence. Both used a single frame per row, chosen as the latest frame at or before `t - 1 AU/v(t)`. That instant is a point estimate of when the plasma left the Sun, computed from the speed measured *at L1*; when the observed speed differs from the propagation speed the estimate is wrong, and the single frame can miss the eruption. This stage tests that limitation instead of describing it.

## Design

Three arms on one row set:

* `tabular` - the 64 tabular features, no imagery;
* `single` - fusion, k = 1: the same arm as stage 35's `six_hourly`, so it is the reproduction anchor as well as the comparison arm;
* `stack` - `fusion_stack`, k = 3: the same convolutional branch applied to each of the 3 most recent frames at or before the aligned instant, with the 64-d embeddings averaged.

The stack has **the same number of parameters** as the single-frame arm (38,288 in the branch), because the branch is shared across frames and the embeddings are mean-pooled. A win therefore cannot be explained by capacity. Being a mean, the pooling is order-invariant: this stage tests *more temporal context*, not *motion* - an ordered temporal encoder would change the parameter count and confound the comparison.

Rows, features, head, optimiser, seeds, the 30-epoch budget, the early-stopping rule (validation MAE, patience 5) and the residual target `y - current value` are identical across arms. A row is kept only if a frame exists in both caches (57,969 train / 26,280 val / 52,839 test), which is exactly the row set of stages 34 and 35.

The window columns are consecutive frames in the corpus timeline, so their spacing is the archive's own rather than a fixed 6 h offset: a gap widens the window instead of repeating a frame. Measured on the training rows, the median step is 6.00 h, the median span 12.00 h, the 95th percentile 12.00 h and the maximum 210.00 h; 0.60% of windows are wider than one and a half nominal steps, and 21 rows sit so close to the start of the corpus that their window repeats the first frame. Nothing after the aligned instant is ever included, so the rule stays causal for the same reason stage 34's is.

## The two comparisons

**Stack against tabular** (0.5 % floor) asks whether imagery helps at all once the model can see a window. **Stack against single** (0.5 % floor) asks whether the window is what was missing, holding branch, rows and seeds fixed.

## Result

**Against the tabular baseline:** 0 of 20 tasks improve by a material amount and 9 degrade materially, where material means |delta MAE| >= 0.5 % of the base arm's MAE. On MAE itself, tabular is lower on MAE at the median task.

**Against the single frame:** 1 of 20 tasks improve materially and 2 degrade; the single-frame arm is lower on MAE at the median task.

| Task | MAE tabular | MAE single | MAE stack | stack - tabular | stack - single | Material vs tabular | Material vs single |
|---|---|---|---|---|---|---|---|
| \|B\| +1 h | 0.4981 | 0.4979 | 0.4977 | -0.0003 | -0.0002 | stack | stack |
| \|B\| +3 h | 0.9326 | 0.9339 | 0.9331 | +0.0005 | -0.0008 | neither | stack |
| \|B\| +6 h | 1.3116 | 1.3213 | 1.3245 | +0.0129 | +0.0032 | tabular | single |
| \|B\| +12 h | 1.7860 | 1.8001 | 1.7974 | +0.0113 | -0.0027 | tabular | stack |
| \|B\| +24 h | 2.3414 | 2.3680 | 2.3899 | +0.0485 | +0.0219 | tabular | single |
| Bz +1 h | 1.5151 | 1.5150 | 1.5150 | -0.0002 | -0.0000 | stack | neither |
| Bz +3 h | 2.2695 | 2.2691 | 2.2693 | -0.0002 | +0.0002 | neither | neither |
| Bz +6 h | 2.6563 | 2.6581 | 2.6569 | +0.0005 | -0.0013 | tabular | stack |
| Bz +12 h | 2.9771 | 2.9777 | 2.9783 | +0.0011 | +0.0005 | neither | neither |
| Bz +24 h | 3.1203 | 3.1203 | 3.1205 | +0.0002 | +0.0002 | neither | neither |
| Vsw +1 h | 8.5360 | 8.5191 | 8.5243 | -0.0117 | +0.0052 | stack | single |
| Vsw +3 h | 14.9969 | 15.3106 | 15.2931 | +0.2962 | -0.0175 | tabular | neither |
| Vsw +6 h | 21.5921 | 22.5046 | 22.4900 | +0.8980 | -0.0146 | tabular | neither |
| Vsw +12 h | 32.0214 | 34.4552 | 34.7870 | +2.7655 | +0.3318 | tabular | single |
| Vsw +24 h | 47.4478 | 50.2806 | 49.9883 | +2.5405 | -0.2923 | tabular | stack |
| Np +1 h | 0.8763 | 0.8757 | 0.8750 | -0.0013 | -0.0007 | stack | stack |
| Np +3 h | 1.6604 | 1.6578 | 1.6587 | -0.0017 | +0.0009 | stack | single |
| Np +6 h | 2.2899 | 2.2998 | 2.3028 | +0.0130 | +0.0030 | tabular | single |
| Np +12 h | 3.0012 | 2.9962 | 2.9957 | -0.0054 | -0.0004 | stack | neither |
| Np +24 h | 3.7425 | 3.7575 | 3.7679 | +0.0254 | +0.0104 | tabular | single |

## Verdict

The verdict names below are the pre-registered stage-18 labels, kept verbatim from stages 34 and 35 so the stages stay comparable. Under the second heading they refer to the **number of frames**, not to imagery as such: `keep_image_input` there means the window is materially better than the single frame.

**Imagery with a window, against the tabular baseline** (material reading, the one to quote):

* **|B|** - `reject_image_input` (0 material win(s), 3 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `reject_image_input` (0 material win(s), 4 material loss(es) of 5 horizons)
* **Np** - `reject_image_input` (0 material win(s), 2 material loss(es) of 5 horizons)

Across all 20 tasks: **0 material wins, 9 material losses**; largest loss +8.64 % of MAE.

**The window, with the branch held fixed** (stack minus single):

* **|B|** - `no_material_effect` (0 material win(s), 1 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `no_material_effect` (1 material win(s), 1 material loss(es) of 5 horizons)
* **Np** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)

Across all 20 tasks: **1 material wins, 2 material losses**; largest loss +0.96 % of MAE.

So the window removes part of the damage without repairing it: with the branch and the rows held fixed, the 3-frame stack improves 1 of 20 tasks by a material amount against the single frame and loses 2, but no parameter reaches the two-win threshold, so nothing is kept. Against the tabular baseline the same arm still wins 0 and loses 9.

## What this does and does not establish

It establishes that **temporal context recovers some of the damage and nothing more**: the window is material on 1 of 20 tasks when the branch is held fixed, with 2 material losses, but the wins do not cluster on a parameter, so the two-win threshold is not reached and the image input remains rejected against the tabular baseline.

It does **not** establish that imagery cannot help in principle. Three limits are untouched by this stage and each is a separate experiment:

1. **Resolution.** Frames are 64x64 block means of 1024x1024 images, which discard active-region loops, sigmoids and filament detail.
2. **Order.** The window is mean-pooled, so the model sees *which* frames were there but not *in what order* the corona changed. A temporal encoder would test motion rather than context.
3. **Association.** The window is centred on a point estimate derived from the L1 speed; a CME that arrives at a very different speed from the one predicted by the transit-time model is still mis-centred, and 3 frames at a 6.0 h median step cover only 12.0 h of a transit that can be uncertain by days.

## Reproduction

Kernels run deterministically (`cudnn.deterministic`, `use_deterministic_algorithms(True, warn_only=True)`), as in stages 34 and 35. The caches are rebuilt from the raw FITS files when absent and are not committed.

The cross-check from the other side is the same claim: the `single` arm lands within 4.44e-16 of MAE of stage 35's `six_hourly` arm over 40 matched fits, so this build reproduces the previous one where they overlap.

## Compute

120 fits, 54.1 min of training, device `cuda`. Median epochs per arm: tabular 10, single 8, stack 8. 52,839 test rows per task feed the bootstrap.
