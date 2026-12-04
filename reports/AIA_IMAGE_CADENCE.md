# AIA cadence ablation: daily vs 6-hourly imagery (DEC-049)

Stage 34 measured daily AIA imagery as a direct model input and rejected it - 0 material wins, 7 material losses - and named its own largest weakness in the same paragraph: with one frame per day at 00:00 UTC, a 6 h and a 24 h target are aligned to the **same frame**, so the image cannot carry the difference between them. This stage removes that limitation instead of arguing about it.

The 6-hourly corpus was acquired separately (DEC-037) and is essentially complete: 22,540 frames, 2010-05-13 to 2026-01-10, four frames per day per wavelength, against 5,625 frames for the daily corpus.

## Design

Three arms on one row set:

* `tabular` - the 64 tabular features, no imagery;
* `daily` - fusion, image chosen from the daily corpus;
* `six_hourly` - fusion, identical branch, image chosen from the 6-hourly corpus.

Rows, features, head, optimiser, seeds, the 30-epoch budget, the early-stopping rule (validation MAE, patience 5) and the residual target `y - current value` are identical across arms. A row is kept only if a frame exists in **both** caches, so no arm sees a different population. The handful of rows only the 6-hourly corpus could reach are excluded from all three arms for that reason.

The row set coincides exactly with stage 34's (57,969 / 26,280 / 52,839), because every row with a daily frame also has a 6-hourly frame - the finer corpus is a superset. The `daily` arm is therefore a re-fit of the stage-34 `fusion` arm under identical rows, seeds, epochs and code, not a different experiment: measured against `results\exp_21_aia_image\aia_image.csv` over 40 matched fits, the largest absolute difference is 7.11e-15 of MAE. That agreement is what lets `six_hourly - daily` be read as a cadence comparison rather than a comparison of two experiments.

Rows: train 57,969, validation 26,280, test 52,839 (dropped 3,399/0/9 for lack of a frame).

## The two comparisons

* **`six_hourly - tabular`** - does imagery help at all, when it is given the finest cadence the project holds? This is stage 34's question with its main handicap removed.
* **`six_hourly - daily`** - does cadence help, with the branch held fixed? Same parameters, same rows, same seeds; the only thing that changes is which frame the alignment rule selects.

## Result

**Against the tabular baseline:** 0 of 20 tasks improve by a material amount and 7 degrade materially, where material means |delta MAE| >= 0.5 % of the tabular MAE. On MAE itself, the median task moves by 0.0016 of MAE in favour of tabular over the 6-hourly arm.

**Against the daily image arm:** 2 of 20 tasks improve materially and 0 degrade; the median task is a tie between the 6-hourly arm and the daily arm.

| Task | MAE tabular | MAE daily | MAE 6-hourly | 6h - tabular | 6h - daily | Material vs tabular | Material vs daily |
|---|---|---|---|---|---|---|---|
| \|B\| +1 h | 0.4981 | 0.4978 | 0.4979 | -0.0001 | +0.0001 | neither | neither |
| \|B\| +3 h | 0.9326 | 0.9334 | 0.9339 | +0.0013 | +0.0005 | neither | neither |
| \|B\| +6 h | 1.3116 | 1.3524 | 1.3213 | +0.0097 | -0.0311 | tabular | six_hourly |
| \|B\| +12 h | 1.7860 | 1.8060 | 1.8001 | +0.0140 | -0.0060 | tabular | neither |
| \|B\| +24 h | 2.3414 | 2.3765 | 2.3680 | +0.0267 | -0.0085 | tabular | neither |
| Bz +1 h | 1.5151 | 1.5150 | 1.5150 | -0.0001 | +0.0000 | neither | neither |
| Bz +3 h | 2.2695 | 2.2690 | 2.2691 | -0.0004 | +0.0000 | neither | neither |
| Bz +6 h | 2.6563 | 2.6563 | 2.6581 | +0.0018 | +0.0019 | neither | neither |
| Bz +12 h | 2.9771 | 2.9777 | 2.9777 | +0.0006 | +0.0001 | neither | neither |
| Bz +24 h | 3.1203 | 3.1200 | 3.1203 | -0.0000 | +0.0003 | neither | neither |
| Vsw +1 h | 8.5360 | 8.5179 | 8.5191 | -0.0169 | +0.0012 | neither | neither |
| Vsw +3 h | 14.9969 | 15.2833 | 15.3106 | +0.3137 | +0.0273 | tabular | neither |
| Vsw +6 h | 21.5921 | 22.5883 | 22.5046 | +0.9125 | -0.0838 | tabular | neither |
| Vsw +12 h | 32.0214 | 34.3844 | 34.4552 | +2.4337 | +0.0708 | tabular | neither |
| Vsw +24 h | 47.4478 | 55.5864 | 50.2806 | +2.8328 | -5.3058 | tabular | six_hourly |
| Np +1 h | 0.8763 | 0.8758 | 0.8757 | -0.0007 | -0.0002 | neither | neither |
| Np +3 h | 1.6604 | 1.6597 | 1.6578 | -0.0026 | -0.0020 | neither | neither |
| Np +6 h | 2.2899 | 2.2999 | 2.2998 | +0.0100 | -0.0000 | neither | neither |
| Np +12 h | 3.0012 | 2.9968 | 2.9962 | -0.0050 | -0.0006 | neither | neither |
| Np +24 h | 3.7425 | 3.7488 | 3.7575 | +0.0150 | +0.0088 | neither | neither |

Negative deltas favour the 6-hourly image arm.

## Verdict

The verdict names below are the pre-registered stage-18 labels, kept verbatim from stage 34 so the two stages stay comparable. Under the second heading they refer to the **frame interval**, not to imagery as such: `keep_image_input` there means the 6-hourly frame is materially better than the daily one.

**Imagery at 6-hourly cadence, against the tabular baseline** (material reading, the one to quote):

* **|B|** - `reject_image_input` (0 material win(s), 3 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `reject_image_input` (0 material win(s), 4 material loss(es) of 5 horizons)
* **Np** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)

Across all 20 tasks: **0 material wins, 7 material losses**; largest loss +7.60 % of MAE.

**Cadence, with the branch held fixed** (6-hourly minus daily):

* **|B|** - `no_material_effect` (1 material win(s), 0 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `no_material_effect` (1 material win(s), 0 material loss(es) of 5 horizons)
* **Np** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)

Across all 20 tasks: **2 material wins, 0 material losses**.

So cadence removes part of the damage without repairing it: with the branch and the rows held fixed, the 6-hourly frames improve 2 of 20 tasks by a material amount against the daily ones and lose 0, but no parameter reaches the two-win threshold, so nothing is kept. Against the tabular baseline the same arm still wins 0 and loses 7, so the image input stays rejected.

## What this does and does not establish

It establishes that **cadence recovers some of the daily arm's damage and nothing more**: the frame interval is material on 2 of 20 tasks when the branch is held fixed, with 0 material losses, but the wins do not cluster on a parameter, so the two-win threshold is not reached and the image input remains rejected against the tabular baseline.

The 6-hourly corpus lets the alignment rule place the frame within 6 h of the estimated launch time instead of within 24 h, and on these rows that change moves the MAE by the amounts in the table above - reported per task rather than summarised into a claim.

It does not establish that SDO/AIA is uninformative about the solar wind. Three limits remain, and they are limits of this experiment, not of the instrument:

1. **Spatial resolution.** 64x64 block means keep the large-scale corona and discard active-region loops, sigmoids and filament channels - the structures that launch CMEs.
2. **Alignment.** `t - 1 AU / v(t)` is a point estimate of the launch time; a CME observed 2 h after the estimate is invisible to a rule that only looks backwards.
3. **Branch capacity.** The convolutional branch is 38,288 parameters, trained for at most 30 epochs on 57,969 rows. Stage 33 already shows capacity is not the binding constraint on the tabular side, but that result does not transfer to a convolutional encoder without being tested.

## Reproduction

Kernels run deterministically (`cudnn.deterministic`, `use_deterministic_algorithms(True, warn_only=True)`), as in stage 34. Two full runs of this stage at the same commit were compared cell by cell: every MAE, R^2, epoch count, bootstrap interval and verdict was bit-identical, and only the wall-clock `train_seconds` differed. The caches are rebuilt from the raw FITS files when absent and are not committed.

The cross-check from the other side is the same claim: the `daily` arm lands within 7.11e-15 of MAE of stage 34's `fusion` arm over 40 matched fits, so this build reproduces the previous one where they overlap.

## Compute

120 fits, 32.0 min of training, device `cuda`. Median epochs per arm: tabular 11, daily 7, 6-hourly 7. 52,839 test rows per task feed the bootstrap.
