# AIA association: centring the frame on the forecast horizon (DEC-054)

Stages 34 to 37 rejected AIA imagery as a direct model input at daily cadence, at 6-hourly cadence, with a three-frame window, and at 128x128 resolution. Every one of them aligned a row to the same instant: the latest frame at or before `t - 1 AU/v(t)`. That is when the plasma *currently arriving at L1* left the Sun. The target of every task, though, is the value at `t + h`, and the plasma arriving at `t + h` left the Sun at `t + h - tau`. So for every task with h > 0 the frame is systematically exactly `h` hours early - a bias in the same direction every time, not noise. Stage 36's report named association as one of three untouched limits; this stage removes that bias and measures whether it matters.

## Design

Three arms on one row set:

* `tabular` - the 64 tabular features, no imagery;
* `align_now` - `fusion`, one frame at `t - 1 AU/v(t)`: the same arm as stage 35's `six_hourly`, so it is the reproduction anchor as well as the comparison arm;
* `align_fc` - `fusion`, one frame at `t + h - 1 AU/v(t)`: the same branch, the same standardisation, the same rows, the same seeds.

Only one thing differs between the two image arms, which is the point. Both use the same `fusion` kind, so the parameter count is identical (63,121 in both, of which 38,288 in the branch) and the stage aborts if that ever stops being true; the estimator is unchanged (still `tau = 1 AU/v(t)`, so the *stochastic* error in tau is held constant and only the centring moves); and the z-score is derived from `align_now`'s own training frames and applied to both arms, so a frame `align_fc` selects that `align_now` never does is still scored against identical statistics. What changes is which frame the encoder reads.

**Causality is measured, not argued.** The propagation delay is at least **38.1 h** on every row of the corpus (the fastest wind observed is 1092 km/s), which exceeds the largest horizon of 24 h, so `t + h - tau <= t` everywhere and no frame from the future can enter a row. Only `v(t)` is used: evaluating tau at `t + h` would borrow a speed measurement that has not happened yet, which is exactly the kind of leak this pipeline is built to prevent. The stage aborts if the inequality ever fails.

Rows are stages 35/36/37's exactly (57,969 train / 26,280 val / 52,839 test): a daily frame and a current-alignment frame must both exist, and the corrected index never takes part in the rule, so `align_now` is fitted on the population stage 35 fitted on.

Where the corrected instant finds no frame inside the 7-day tolerance it falls back to the current instant: **25 of 685,440 index values (0.0036 %)**, all in training, counted here rather than absorbed silently.

The correction is not cosmetic - it changes which frame the encoder reads, and it changes it in proportion to the horizon:

| Horizon | Rows seeing a different frame | Median offset |
|---|---|---|
| +1 h | 16.5 % | +0 h |
| +3 h | 49.3 % | +0 h |
| +6 h | 98.6 % | +6 h |
| +12 h | 99.5 % | +12 h |
| +24 h | 99.7 % | +24 h |

## The two comparisons

**Corrected against tabular** (0.5 % floor) asks whether imagery helps at all once the frame is centred on the material being forecast. **Corrected against the current alignment** (0.5 % floor) asks whether the horizon bias is what was missing, holding rows, seeds, branch, head and parameter count fixed.

## Result

**Against the tabular baseline:** 0 of 20 tasks improve by a material amount and 7 degrade materially, where material means |delta MAE| >= 0.5 % of the base arm's MAE. On MAE itself, tabular is lower on MAE at the median task.

**Against the current alignment:** 2 of 20 tasks improve materially and 2 degrade; the corrected arm is lower on MAE at the median task.

| Task | MAE tabular | MAE current | MAE corrected | R2 tabular | R2 current | R2 corrected | corrected - tabular | corrected - current | Favours vs tabular | Favours vs current |
|---|---|---|---|---|---|---|---|---|---|---|
| \|B\| +1 h | 0.4981 | 0.4979 | 0.4979 | 0.9225 | 0.9226 | 0.9226 | -0.0002 | -0.0000 | neither | neither |
| \|B\| +3 h | 0.9326 | 0.9339 | 0.9332 | 0.7499 | 0.7501 | 0.7501 | +0.0006 | -0.0007 | neither | align_fc |
| \|B\| +6 h | 1.3116 | 1.3213 | 1.3200 | 0.5285 | 0.5278 | 0.5287 | +0.0084 | -0.0013 | tabular | neither |
| \|B\| +12 h | 1.7860 | 1.8001 | 1.8045 | 0.1479 | 0.1462 | 0.1452 | +0.0185 | +0.0044 | tabular | align_now |
| \|B\| +24 h | 2.3414 | 2.3680 | 2.3802 | -0.3371 | -0.3481 | -0.3448 | +0.0388 | +0.0122 | tabular | align_now |
| Bz +1 h | 1.5151 | 1.5150 | 1.5149 | 0.4810 | 0.4810 | 0.4810 | -0.0002 | -0.0001 | align_fc | align_fc |
| Bz +3 h | 2.2695 | 2.2691 | 2.2691 | -0.0949 | -0.0947 | -0.0947 | -0.0004 | -0.0000 | align_fc | neither |
| Bz +6 h | 2.6563 | 2.6581 | 2.6571 | -0.4389 | -0.4407 | -0.4395 | +0.0007 | -0.0011 | tabular | align_fc |
| Bz +12 h | 2.9771 | 2.9777 | 2.9778 | -0.8083 | -0.8091 | -0.8091 | +0.0007 | +0.0001 | tabular | neither |
| Bz +24 h | 3.1203 | 3.1203 | 3.1204 | -0.9387 | -0.9391 | -0.9388 | +0.0001 | +0.0001 | neither | neither |
| Vsw +1 h | 8.5360 | 8.5191 | 8.5245 | 0.9807 | 0.9808 | 0.9808 | -0.0115 | +0.0053 | align_fc | align_now |
| Vsw +3 h | 14.9969 | 15.3106 | 15.3228 | 0.9424 | 0.9404 | 0.9404 | +0.3260 | +0.0123 | tabular | neither |
| Vsw +6 h | 21.5921 | 22.5046 | 22.8263 | 0.8815 | 0.8753 | 0.8727 | +1.2342 | +0.3217 | tabular | align_now |
| Vsw +12 h | 32.0214 | 34.4552 | 33.9962 | 0.7496 | 0.7331 | 0.7313 | +1.9747 | -0.4590 | tabular | align_fc |
| Vsw +24 h | 47.4478 | 50.2806 | 49.9483 | 0.5019 | 0.4722 | 0.4719 | +2.5005 | -0.3323 | tabular | neither |
| Np +1 h | 0.8763 | 0.8757 | 0.8760 | 0.8484 | 0.8484 | 0.8484 | -0.0004 | +0.0003 | align_fc | align_now |
| Np +3 h | 1.6604 | 1.6578 | 1.6570 | 0.5400 | 0.5401 | 0.5400 | -0.0033 | -0.0007 | align_fc | align_fc |
| Np +6 h | 2.2899 | 2.2998 | 2.2978 | 0.2450 | 0.2446 | 0.2447 | +0.0080 | -0.0020 | tabular | align_fc |
| Np +12 h | 3.0012 | 2.9962 | 2.9981 | -0.0980 | -0.0957 | -0.0957 | -0.0031 | +0.0019 | neither | align_now |
| Np +24 h | 3.7425 | 3.7575 | 3.7550 | -0.5197 | -0.5049 | -0.5171 | +0.0125 | -0.0026 | tabular | neither |

## Verdict

The verdict names below are the pre-registered stage-18 labels, kept verbatim from stages 34 to 37 so the stages stay comparable. Under the second heading they refer to the **centring of the frame**, not to imagery as such: `keep_image_input` there means centring on `t + h - tau` is materially better than centring on `t - tau`.

**Imagery with the corrected centring, against the tabular baseline** (material reading, the one to quote):

* **|B|** - `reject_image_input` (0 material win(s), 3 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `reject_image_input` (0 material win(s), 4 material loss(es) of 5 horizons)
* **Np** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)

Across all 20 tasks: **0 material wins, 7 material losses**; largest loss +6.17 % of MAE.

**Centring, with rows and capacity held fixed** (corrected minus current):

* **|B|** - `no_material_effect` (0 material win(s), 1 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `keep_image_input` (2 material win(s), 1 material loss(es) of 5 horizons)
* **Np** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)

Across all 20 tasks: **2 material wins, 2 material losses**; largest loss +1.43 % of MAE.

So correcting the instant helps the image arm without rescuing it: with the rows, the branch and the seeds held fixed, centring on t + h - tau beats the current alignment on 2 of 20 tasks by a material amount and loses 2, which keeps Vsw for the centring. Against the tabular baseline the same arm wins 0 and loses 7, so imagery with the corrected centring is still rejected.

## What this does and does not establish

It establishes that **where the frame is centred matters, but it is not what was missing**: with the rows, the branch and the seeds held fixed, centring on t + h - tau beats centring on t - tau on 2 of 20 tasks by a material amount, which the pre-registered rule keeps for Vsw - and under that second heading the label describes the centring, not imagery as such. Against the tabular baseline the same arm wins 0 and loses 7, so imagery with the corrected centring is still rejected: the correction removes part of the damage without repairing it.

It does **not** establish that imagery cannot help in principle. Three limits are untouched by this stage and each is a separate experiment:

1. **Stochastic association.** `tau` is still a point estimate built from the speed measured at L1. This stage removes the *systematic* `h`-hour bias; a CME that propagates very differently from that estimate is still mis-centred by days, at any centring rule, and only a launch-time source other than `1 AU/v(t)` can address that.
2. **Capacity.** The branch is fixed at 38,288 parameters by construction, because changing it would confound this comparison. Whether a larger encoder reads the frames better is a separate experiment.
3. **Content.** After cadence (stage 35), window (stage 36), resolution (stage 37) and centring (this stage) have each been tested and none has rescued the input, the accumulating evidence points at the input itself: full-disk 193 and 211 A block means may not carry usable signal for L1 solar wind at 1-24 h. That is a claim about the features, not about the architecture.

## Reproduction

Kernels run deterministically (`cudnn.deterministic`, `use_deterministic_algorithms(True, warn_only=True)`), as in stages 34 to 37. Both image caches are rebuilt from the raw FITS files when absent and are not committed; they are derived data, not evidence.

The cross-check from the other side is the same claim: the `align_now` arm lands within 4.44e-16 of MAE of stage 35's `six_hourly` arm over 40 matched fits, so this build reproduces the previous one where they overlap and `align_fc - align_now` is an association comparison rather than a re-run.

## Compute

120 fits, 35.9 min of training, device `cuda`. Median epochs per arm: tabular 10, align_now 8, align_fc 7. 52,839 test rows per task feed the bootstrap.
