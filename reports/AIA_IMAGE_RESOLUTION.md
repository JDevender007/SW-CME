# AIA resolution: 64x64 vs 128x128 (DEC-052)

Stages 34, 35 and 36 rejected AIA imagery as a direct model input at daily cadence, at 6-hourly cadence, and with a three-frame window. All three fed the encoder 64x64 block means of a 4096x4096 full-disk frame: enough to keep the disc's brightness, not enough to show an active region. Stage 36's report named resolution as the first of three untouched limits. This stage tests that limit instead of describing it.

## Design

Three arms on one row set:

* `tabular` - the 64 tabular features, no imagery;
* `res64` - `fusion`, one 64x64 frame: the same arm as stage 35's `six_hourly`, so it is the reproduction anchor as well as the comparison arm;
* `res128` - `fusion128`, one 128x128 frame: four times the pixels, with the first convolution at stride 4 instead of 2.

The stride is the whole design. 128/4 = 64/2 = 32, so both arms build the same 32x32 feature map from the same 16 filters of 5x5, every downstream layer has the same shape, and the parameter count is bit-for-bit identical (63,121 in both, of which 38,288 in the branch). A win cannot be explained by capacity and a loss cannot be dismissed as one: this is a resolution ablation, not a bigger model. Both halves of that claim are read off the instantiated networks at run time and the stage aborts if they disagree.

Rows, features, head, optimiser, seeds, the 30-epoch budget, the early-stopping rule (validation MAE, patience 5) and the residual target `y - current value` are identical across arms. A row is kept only if a frame exists in all three caches (57,969 train / 26,280 val / 52,839 test), which is exactly the row set of stages 34, 35 and 36 - the daily cache takes part in the rule so that `res64` reproduces stage 35 rather than nearly reproducing it.

The two resolutions are built from the same raw FITS files and cover the same 22,540 timestamps, so one alignment path serves both and each cache is z-scored over the frames its own training rows use. Only the pixels differ.

## The two comparisons

**128 px against tabular** (0.5 % floor) asks whether imagery helps at all once the encoder can see the active region. **128 px against 64 px** (0.5 % floor) asks whether resolution is what was missing, holding rows, seeds, branch, head and parameter count fixed.

## Result

**Against the tabular baseline:** 0 of 20 tasks improve by a material amount and 8 degrade materially, where material means |delta MAE| >= 0.5 % of the base arm's MAE. On MAE itself, tabular is lower on MAE at the median task.

**Against the 64 px arm:** 0 of 20 tasks improve materially and 3 degrade; the 64 px arm is lower on MAE at the median task.

| Task | MAE tabular | MAE 64 px | MAE 128 px | R2 tabular | R2 64 px | R2 128 px | 128 - tabular | 128 - 64 px | Favours vs tabular | Favours vs 64 px |
|---|---|---|---|---|---|---|---|---|---|---|
| \|B\| +1 h | 0.4981 | 0.4979 | 0.4978 | 0.9225 | 0.9226 | 0.9225 | -0.0002 | -0.0001 | neither | neither |
| \|B\| +3 h | 0.9326 | 0.9339 | 0.9390 | 0.7499 | 0.7501 | 0.7489 | +0.0064 | +0.0051 | tabular | res64 |
| \|B\| +6 h | 1.3116 | 1.3213 | 1.3207 | 0.5285 | 0.5278 | 0.5277 | +0.0090 | -0.0006 | tabular | neither |
| \|B\| +12 h | 1.7860 | 1.8001 | 1.8040 | 0.1479 | 0.1462 | 0.1450 | +0.0180 | +0.0039 | tabular | res64 |
| \|B\| +24 h | 2.3414 | 2.3680 | 2.3820 | -0.3371 | -0.3481 | -0.3533 | +0.0407 | +0.0140 | tabular | res64 |
| Bz +1 h | 1.5151 | 1.5150 | 1.5150 | 0.4810 | 0.4810 | 0.4810 | -0.0002 | -0.0000 | res128 | res128 |
| Bz +3 h | 2.2695 | 2.2691 | 2.2692 | -0.0949 | -0.0947 | -0.0947 | -0.0003 | +0.0001 | res128 | res64 |
| Bz +6 h | 2.6563 | 2.6581 | 2.6562 | -0.4389 | -0.4407 | -0.4387 | -0.0002 | -0.0020 | neither | res128 |
| Bz +12 h | 2.9771 | 2.9777 | 2.9783 | -0.8083 | -0.8091 | -0.8095 | +0.0011 | +0.0005 | tabular | neither |
| Bz +24 h | 3.1203 | 3.1203 | 3.1204 | -0.9387 | -0.9391 | -0.9392 | +0.0001 | +0.0001 | neither | neither |
| Vsw +1 h | 8.5360 | 8.5191 | 8.5372 | 0.9807 | 0.9808 | 0.9808 | +0.0012 | +0.0181 | neither | res64 |
| Vsw +3 h | 14.9969 | 15.3106 | 15.3171 | 0.9424 | 0.9404 | 0.9404 | +0.3202 | +0.0065 | tabular | neither |
| Vsw +6 h | 21.5921 | 22.5046 | 22.5743 | 0.8815 | 0.8753 | 0.8739 | +0.9823 | +0.0697 | tabular | neither |
| Vsw +12 h | 32.0214 | 34.4552 | 34.4536 | 0.7496 | 0.7331 | 0.7352 | +2.4322 | -0.0016 | tabular | neither |
| Vsw +24 h | 47.4478 | 50.2806 | 51.2732 | 0.5019 | 0.4722 | 0.4612 | +3.8254 | +0.9926 | tabular | res64 |
| Np +1 h | 0.8763 | 0.8757 | 0.8756 | 0.8484 | 0.8484 | 0.8484 | -0.0008 | -0.0001 | res128 | res128 |
| Np +3 h | 1.6604 | 1.6578 | 1.6581 | 0.5400 | 0.5401 | 0.5401 | -0.0023 | +0.0003 | res128 | neither |
| Np +6 h | 2.2899 | 2.2998 | 2.2991 | 0.2450 | 0.2446 | 0.2447 | +0.0092 | -0.0008 | tabular | neither |
| Np +12 h | 3.0012 | 2.9962 | 2.9944 | -0.0980 | -0.0957 | -0.0955 | -0.0068 | -0.0018 | res128 | neither |
| Np +24 h | 3.7425 | 3.7575 | 3.7407 | -0.5197 | -0.5049 | -0.5108 | -0.0018 | -0.0169 | neither | res128 |

## Verdict

The verdict names below are the pre-registered stage-18 labels, kept verbatim from stages 34 to 36 so the stages stay comparable. Under the second heading they refer to the **resolution of the frame**, not to imagery as such: `keep_image_input` there means 128x128 is materially better than 64x64.

**Imagery at 128 px, against the tabular baseline** (material reading, the one to quote):

* **|B|** - `reject_image_input` (0 material win(s), 4 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `reject_image_input` (0 material win(s), 4 material loss(es) of 5 horizons)
* **Np** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)

Across all 20 tasks: **0 material wins, 8 material losses**; largest loss +8.06 % of MAE.

**Resolution, with rows and capacity held fixed** (128 px minus 64 px):

* **|B|** - `reject_image_input` (0 material win(s), 2 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `no_material_effect` (0 material win(s), 1 material loss(es) of 5 horizons)
* **Np** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)

Across all 20 tasks: **0 material wins, 3 material losses**; largest loss +1.97 % of MAE.

So both readings are negative. Finer pixels do not beat the tabular baseline, and they do not beat the 64 px arm either: the resolution hypothesis that stage 36 left open is tested here and does not hold. The parameters whose material effects exist at all are \|B\|, Vsw, and they are losses rather than wins.

## What this does and does not establish

It establishes that **the encoder's resolution is not the binding constraint**: quadrupling the pixel count changes nothing material on any of the 20 tasks, so the image input stays rejected for a reason that is not how finely the frame is sampled. The remaining candidate reasons are the alignment instant and the branch's capacity, and the next stage can test one of them without re-treading this one.

It does **not** establish that imagery cannot help in principle. Two limits are untouched by this stage and each is a separate experiment:

1. **Order.** The encoder still sees one frame per row, so it cannot see how the corona changed on the way to the eruption. A temporal encoder would test motion rather than context - and stage 36 showed that giving the same branch three mean-pooled frames is not enough either.
2. **Association.** The frame is centred on a point estimate of launch time built from the speed measured at L1; a CME that propagates very differently from that estimate is still mis-centred, at any resolution.
3. **Capacity.** The branch is fixed at 38,288 parameters by construction, because changing it would confound this comparison. Whether a larger encoder reads the pixels better is a separate experiment.

## Reproduction

Kernels run deterministically (`cudnn.deterministic`, `use_deterministic_algorithms(True, warn_only=True)`), as in stages 34 to 36. The 128 px cache is rebuilt from the raw FITS files when absent and is not committed; it is not committed because it is 1.3 GB of derived float16, not because it cannot be regenerated.

The cross-check from the other side is the same claim: the `res64` arm lands within 4.44e-16 of MAE of stage 35's `six_hourly` arm over 40 matched fits, so this build reproduces the previous one where they overlap.

## Compute

120 fits, 46.6 min of training, device `cuda`. Median epochs per arm: tabular 10, res64 8, res128 8. 52,839 test rows per task feed the bootstrap.
