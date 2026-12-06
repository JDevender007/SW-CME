# AIA field-of-view probe: does a central crop change the input verdict (DEC-061)

Stages 34 to 41 varied cadence, temporal window, resolution, centring, source instant, row-to-frame pairing and branch capacity - and every one of them kept the same field of view: the full disk, 128x128 down-sampled to 64x64, so 16 raw pixels land in every model pixel and the central region that sources near-Earth solar wind is averaged with the off-disk background around it. DEC-061 takes the field of view as its own experiment, because it is the one input-side candidate that changes what the model sees rather than how it sees it.

## Design

Three arms on one row set:

* `tabular` - the 64 tabular features, no imagery;
* `align_fc` - `fusion`, **full-disk** 64 px, one frame at `t + h - 1 AU/v(t)`: stage 40 and 41's arm, reproduced here as an anchor;
* `crop` - `fusion`, **central-crop** 64 px: the central 64x64 of the same frame (offset 32 px), which is the central 512x512 of the raw 1024x1024 - 2.00x the linear resolution over the central quarter-area of the frame, at an identical pixel count.

**The crop is derived, not re-read.** `data\processed\aia_images_6h_crop64.npz` is the central 64x64 spatial slice of stage 37's committed `aia_images_6h_128.npz` (22,540 frames), with `dates` untouched - so it is deterministic, regenerable in three lines, and shares its timestamps with the alignment cache exactly, which the stage asserts before any fit is spent. No other wavelength exists in this environment: the raw corpus on disk holds 193 and 211 A only, so wavelength is recorded as an acquisition question rather than fitted here.

| | Branch parameters | Total parameters | First convolution |
|---|---|---|---|
| `align_fc` and `crop` (`fusion`) | 38,288 | 63,121 | 16 filters, kernel 5, stride 2 |

Both image arms use **one model kind**, so they have identical parameter counts by construction: `crop - align_fc` holds capacity fixed and measures the field of view alone. The stage aborts if the counts differ, if the crop frames are indistinguishable from the full-disk frames (an all-close check - a crop that reads the same pixels is a duplicate, not an experiment), or if the two caches' timestamps are not identical.

Every arm shares one epoch budget, batch size, learning rate and standardisation (30 epochs, patience 5, batch 512, lr 0.001), and the z-score is the transform stages 38 to 41 used, computed from each cache's own training frames - so `align_fc` reproduces stages 40 and 41 and both image arms are scored against identical statistics. Rows are stages 35 to 41's exactly (57,969 train / 26,280 val / 52,839 test), and neither image index takes part in the keep rule.

The alignment itself is causal and asserted: min tau 38.1 h against a 24 h horizon, max instant offset -14.1 h, and 25 of 685,440 index values (0.0036 %) found no frame inside the 7-day tolerance and fell back to the current instant, counted rather than absorbed. The anchor index is stage 38's `corrected_image_index` on every row of every horizon, compared before any fit is spent.

## The two comparisons

**Against the tabular baseline** (0.5 % floor) is the image-against-baseline measurement at this field of view.

**Field-of-view effect** (0.5 % floor) compares `crop` against `align_fc` - identical kind, identical parameter count, identical frames and alignment per row, only the pixels differ. Under this heading the stage-18 labels refer to the crop choice, following stage 37's convention for `res128 - res64`.

`align_fc - tabular` is deliberately **not** classified a third time: stages 34 to 41 answered it. There is no shuffle arm either: stage 41 already measured the pairing question at full disk, and a second permutation would be a second chance.

## Result

**Field-of-view effect:** 1 of 20 tasks improve by a material amount for the crop and 5 degrade, where material means |delta MAE| >= 0.5 % of the full-disk arm's MAE. the full disk is lower on MAE at the median task.

**Against the tabular baseline:** 0 of 20 tasks improve materially and 11 degrade; tabular is lower on MAE at the median task.

| Task | MAE tabular | MAE align_fc (full disk) | MAE crop | crop - tabular | crop - full disk | Favours vs tabular | Favours vs full disk |
|---|---|---|---|---|---|---|---|
| \|B\| +1 h | 0.4981 | 0.4979 | 0.4983 | +0.0003 | +0.0004 | tabular | align_fc |
| \|B\| +3 h | 0.9326 | 0.9332 | 0.9347 | +0.0020 | +0.0014 | tabular | align_fc |
| \|B\| +6 h | 1.3116 | 1.3200 | 1.3265 | +0.0149 | +0.0065 | tabular | align_fc |
| \|B\| +12 h | 1.7860 | 1.8045 | 1.8112 | +0.0252 | +0.0067 | tabular | align_fc |
| \|B\| +24 h | 2.3414 | 2.3802 | 2.4125 | +0.0711 | +0.0323 | tabular | align_fc |
| Bz +1 h | 1.5151 | 1.5149 | 1.5150 | -0.0001 | +0.0001 | crop | align_fc |
| Bz +3 h | 2.2695 | 2.2691 | 2.2694 | -0.0001 | +0.0003 | neither | neither |
| Bz +6 h | 2.6563 | 2.6571 | 2.6608 | +0.0045 | +0.0037 | tabular | align_fc |
| Bz +12 h | 2.9771 | 2.9778 | 2.9802 | +0.0031 | +0.0024 | tabular | align_fc |
| Bz +24 h | 3.1203 | 3.1204 | 3.1228 | +0.0025 | +0.0024 | tabular | align_fc |
| Vsw +1 h | 8.5360 | 8.5245 | 8.5280 | -0.0079 | +0.0036 | neither | neither |
| Vsw +3 h | 14.9969 | 15.3228 | 15.3163 | +0.3194 | -0.0066 | tabular | neither |
| Vsw +6 h | 21.5921 | 22.8263 | 22.5610 | +0.9690 | -0.2652 | tabular | crop |
| Vsw +12 h | 32.0214 | 33.9962 | 34.0220 | +2.0006 | +0.0259 | tabular | neither |
| Vsw +24 h | 47.4478 | 49.9483 | 50.4773 | +3.0295 | +0.5290 | tabular | neither |
| Np +1 h | 0.8763 | 0.8760 | 0.8746 | -0.0017 | -0.0013 | crop | crop |
| Np +3 h | 1.6604 | 1.6570 | 1.6693 | +0.0089 | +0.0123 | tabular | align_fc |
| Np +6 h | 2.2899 | 2.2978 | 2.3036 | +0.0137 | +0.0057 | tabular | align_fc |
| Np +12 h | 3.0012 | 2.9981 | 3.0293 | +0.0282 | +0.0312 | tabular | align_fc |
| Np +24 h | 3.7425 | 3.7550 | 3.9066 | +0.1641 | +0.1516 | tabular | align_fc |

| Task | R2 tabular | R2 align_fc (full disk) | R2 crop |
|---|---|---|---|
| \|B\| +1 h | 0.9225 | 0.9226 | 0.9225 |
| \|B\| +3 h | 0.7499 | 0.7501 | 0.7503 |
| \|B\| +6 h | 0.5285 | 0.5287 | 0.5269 |
| \|B\| +12 h | 0.1479 | 0.1452 | 0.1450 |
| \|B\| +24 h | -0.3371 | -0.3448 | -0.3648 |
| Bz +1 h | 0.4810 | 0.4810 | 0.4810 |
| Bz +3 h | -0.0949 | -0.0947 | -0.0948 |
| Bz +6 h | -0.4389 | -0.4395 | -0.4419 |
| Bz +12 h | -0.8083 | -0.8091 | -0.8107 |
| Bz +24 h | -0.9387 | -0.9388 | -0.9410 |
| Vsw +1 h | 0.9807 | 0.9808 | 0.9808 |
| Vsw +3 h | 0.9424 | 0.9404 | 0.9402 |
| Vsw +6 h | 0.8815 | 0.8727 | 0.8738 |
| Vsw +12 h | 0.7496 | 0.7313 | 0.7316 |
| Vsw +24 h | 0.5019 | 0.4719 | 0.4733 |
| Np +1 h | 0.8484 | 0.8484 | 0.8485 |
| Np +3 h | 0.5400 | 0.5400 | 0.5397 |
| Np +6 h | 0.2450 | 0.2447 | 0.2444 |
| Np +12 h | -0.0980 | -0.0957 | -0.1023 |
| Np +24 h | -0.5197 | -0.5171 | -0.5455 |

### The two comparisons, summarised

| Comparison | Floor | Material wins | Material losses | Median delta MAE | Kept for |
|---|---|---|---|---|---|
| `crop` vs `align_fc` (field-of-view effect) | 0.5 % | 1 | 5 | +0.0037 | - |
| `crop` vs `tabular` | 0.5 % | 0 | 11 | +0.0137 | - |

## Verdict

The verdict names below are the pre-registered stage-18 labels, kept verbatim from stages 34 to 41 so the stages stay comparable. Under the first heading they describe **the field-of-view choice**: `keep_image_input` means the crop is materially better than the full disk at identical capacity. Under the second they have their usual meaning.

**Field-of-view effect, crop against full disk** (material reading, the one to quote):

* **|B|** - `no_material_effect` (0 material win(s), 1 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `no_material_effect` (1 material win(s), 1 material loss(es) of 5 horizons)
* **Np** - `reject_image_input` (0 material win(s), 3 material loss(es) of 5 horizons)

Across all 20 tasks: **1 material wins, 5 material losses**; largest loss +4.04 % of MAE.

**The crop, against the tabular baseline**:

* **|B|** - `reject_image_input` (0 material win(s), 3 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `reject_image_input` (0 material win(s), 4 material loss(es) of 5 horizons)
* **Np** - `reject_image_input` (0 material win(s), 4 material loss(es) of 5 horizons)

Across all 20 tasks: **0 material wins, 11 material losses**; largest loss +6.39 % of MAE.

So the tighter field of view does not help either: with rows, frames, alignment, seeds and capacity held fixed between its two arms, the crop is materially worse on 5 of 20 tasks and better on 1, and the pre-registered rule rejects Np. The full disk was not diluting anything this model can use.

Against the tabular baseline the crop is materially better on 0 of 20 tasks and worse on 11, which it rejects for \|B\|, Vsw, Np.

## What this does and does not establish

It establishes that **field of view is not where the signal is**: with rows, frames, alignment and capacity held fixed, a crop at 2x the linear resolution is materially worse on 5 of 20 tasks and better on 1. The full-disk conclusion from stages 34 to 41 extends to the crop, and field of view joins capacity as an explanation that has been measured and excluded.

Neither classified comparison keeps, so under DEC-061's rule field of view joins capacity as an explanation measured and excluded, and the image input stays rejected with wavelength as the only input-side question left.

It does **not** establish that imagery cannot help in principle. One input-side question remains outside this stage:

1. **Wavelength.** This stage varies how much of the disk is shown, not which emission is shown: 193 and 211 A block means, as in stages 35 to 41. Another channel requires acquiring imagery this environment does not hold (5662 and 5638 daily FITS files at 193 and 211 A are the entire raw corpus on disk), so it is an acquisition decision recorded under DEC-061 rather than a fit.

The epoch budget is the second thing this stage does not vary: every arm ran the same 30-epoch budget with patience 5, so an arm that stopped early is reported under the budget it was pre-registered with rather than re-run with more (DEC-061).

## Reproduction

* `tabular` lands within 7.11e-15 of MAE of `exp_27_aia_content tabular` over 40 matched fits.
* `align_fc` lands within 3.55e-15 of MAE of `exp_27_aia_content align_fc` over 40 matched fits.

The anchor was also checked before any fit was spent: `align_fc`'s index agrees with stage 38's `corrected_image_index` on every row of every horizon (0 rows differ), and the crop cache's timestamps match the alignment cache's exactly. So this build reproduces the previous one where the arms overlap, and `crop - align_fc` is a field-of-view comparison rather than a re-run of an arm that had quietly drifted.

Kernels run deterministically (`cudnn.deterministic`, `use_deterministic_algorithms(True, warn_only=True)`), as in stages 34 to 41. All image caches are derived data, not evidence: they are rebuilt from committed caches or raw FITS when absent and are not committed themselves.

## Compute

120 fits, 34.2 min of training, device `cuda`. Median epochs per arm: tabular 10, align_fc 7, crop 7. 52,839 test rows per task feed the bootstrap.

**Execution note (DEC-061):** this stage ran concurrently with the tail of stage 41 on the shared RTX 3050, then solo until completion (DEC-061) - fit rates were recorded in solo and overlap windows to compare parallel against sequential wall time, and `train_seconds` above is measured under that shared GPU. Per-process seeds and deterministic kernels are unchanged, so the reproduction anchors still hold at the tolerance above.
