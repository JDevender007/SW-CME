# AIA launch-time association: an observed CME launch instead of 1 AU/v(t) (DEC-056)

Stages 34 to 38 rejected AIA imagery as a direct model input at daily cadence, at 6-hourly cadence, with a three-frame window, at 128x128 resolution and with the frame centred on the forecast horizon. Stage 38 named three limits it had not touched, and this stage takes the first: **stochastic association**. `tau` is still a point estimate built from the speed measured at L1, so a CME that propagates differently from `1 AU/v(t)` is mis-centred by days at any centring rule, and only a launch-time source other than `1 AU/v(t)` can address that.

The DONKI CME catalogue carries WSA-ENLIL runs that flag an Earth impact. This stage uses the parent CME's `startTime` as the source instant whenever such a run can be associated with the row, and the point estimate everywhere else.

## Design

Three arms on one row set:

* `tabular` - the 64 tabular features, no imagery;
* `align_fc` - `fusion`, one frame at `t + h - 1 AU/v(t)`: stage 38's arm, reproduced here as an anchor;
* `align_launch` - `fusion`, one frame at the observed CME launch where an association exists, and at `t + h - 1 AU/v(t)` otherwise.

The fallback is stage 38's rule on purpose. It means `align_launch - align_fc` isolates the catalogue alone: the *stochastic* half of association, not a mixture of that and the *systematic* shift stage 38 already measured. Both image arms use the same `fusion` kind, so the parameter count is identical by construction (63,121 in both, of which 38,288 in the branch) and the stage aborts if that stops being true; the z-score is the transform stage 38 used, so `align_fc` reproduces stage 38 and both arms are scored against identical statistics.

**Association is causal by construction and asserted at run time.** A row may use an ENLIL run only if `modelCompletionTime <= t` - the prediction existed when the forecast was made - and `startTime <= t` - the eruption had been observed. The stage aborts if any row reads an instant later than `t`; the largest instant offset actually observed is **-8.0 h**, and the propagation delay itself is at least 38.1 h against a 24 h horizon. The window is 12 h either side of the target instant `t + h`, symmetric because the sign of ENLIL's arrival error is not known in advance, and chosen before the run rather than swept.

The catalogue itself checks out: **786 Earth-flagged runs**, reconciled row by row to the 768 distinct runs this stage uses - 1 arrival precedes its own launch and is physically impossible, 17 are exact repeats of one (launch, arrival, completion) triple, and the rest carry all three timestamps. They span 2010-09-15 to 2026-01-13. The transit is p5 57.8 h / median 80.6 h / p95 112.9 h - a Sun-to-Earth shock, and a different quantity from `time21_5`, the 21.5 R_sun coronagraph crossing, whose median is 7.5 h. The prediction is available before the arrival on 99.2 % of runs, with a median lead of 65.9 h, and the run itself completes 13.7 h after launch.

Rows are stages 35 to 38's exactly (57,969 train / 26,280 val / 52,839 test), and neither image index takes part in the keep rule.

## What the association actually changes

| Horizon | Covered rows | Ambiguous | Shift p10 | Shift median | Shift p90 | Frame differs | Fallbacks |
|---|---|---|---|---|---|---|---|
| +1 h | 11,034 (8.0 %) | 38.3 % | -13.2 h | +17.8 h | +47.4 h | 92.2 % | 0 |
| +3 h | 11,028 (8.0 %) | 38.3 % | -13.8 h | +18.0 h | +47.5 h | 92.0 % | 0 |
| +6 h | 11,023 (8.0 %) | 38.3 % | -14.3 h | +18.1 h | +48.0 h | 92.3 % | 0 |
| +12 h | 11,013 (8.0 %) | 38.3 % | -15.5 h | +18.1 h | +47.9 h | 93.4 % | 7 |
| +24 h | 10,921 (8.0 %) | 38.2 % | -17.0 h | +18.2 h | +47.5 h | 92.6 % | 18 |

Coverage is a **minority of rows** (8.0 to 8.0 %), which is the honest limit of this stage: the catalogue only speaks for the rows an ENLIL-flagged CME can be associated with, and the other rows are identical to `align_fc` by construction (126,054 of 137,088 kept rows at +1 h). Where it does fire the change is real - the median shift runs to +18.2 h and the frame actually changes on up to 93.4 % of covered rows - but 38.3 % of covered rows have more than one arrival inside the window, so the nearest is taken and that ambiguity is reported here rather than hidden. 25 of 685,440 index values (0.0036 %) found no frame inside the 7-day tolerance and fell back to the current instant, counted rather than absorbed.

## The two comparisons

**Launch against tabular** (0.5 % floor) asks whether imagery helps at all once the source instant is observed. **Launch against the point estimate** (0.5 % floor) asks whether the stochastic error in `tau` is what was missing, holding rows, seeds, branch, head and parameter count fixed.

**A mechanism reading was declared in advance (DEC-056) and is reported below as description, not as a verdict:** MAE and R2 restricted to the covered test rows. The verdict is always the all-rows one, because a subset verdict would be a different question asked after seeing the answer.

## Result

**Against the tabular baseline:** 0 of 20 tasks improve by a material amount and 7 degrade materially, where material means |delta MAE| >= 0.5 % of the base arm's MAE. tabular is lower on MAE at the median task.

**Against the point estimate:** 1 of 20 tasks improve materially and 2 degrade; the point estimate is lower on MAE at the median task.

| Task | MAE tabular | MAE point est. | MAE launch | R2 tabular | R2 point est. | R2 launch | launch - tabular | launch - point est. | Favours vs tabular | Favours vs point est. |
|---|---|---|---|---|---|---|---|---|---|---|
| \|B\| +1 h | 0.4981 | 0.4979 | 0.4977 | 0.9225 | 0.9226 | 0.9226 | -0.0004 | -0.0002 | align_launch | align_launch |
| \|B\| +3 h | 0.9326 | 0.9332 | 0.9330 | 0.7499 | 0.7501 | 0.7501 | +0.0004 | -0.0002 | neither | align_launch |
| \|B\| +6 h | 1.3116 | 1.3200 | 1.3187 | 0.5285 | 0.5287 | 0.5284 | +0.0070 | -0.0013 | tabular | align_launch |
| \|B\| +12 h | 1.7860 | 1.8045 | 1.8066 | 0.1479 | 0.1452 | 0.1461 | +0.0206 | +0.0021 | tabular | align_fc |
| \|B\| +24 h | 2.3414 | 2.3802 | 2.3850 | -0.3371 | -0.3448 | -0.3544 | +0.0436 | +0.0048 | tabular | neither |
| Bz +1 h | 1.5151 | 1.5149 | 1.5149 | 0.4810 | 0.4810 | 0.4810 | -0.0002 | -0.0000 | align_launch | align_launch |
| Bz +3 h | 2.2695 | 2.2691 | 2.2691 | -0.0949 | -0.0947 | -0.0947 | -0.0004 | +0.0000 | align_launch | neither |
| Bz +6 h | 2.6563 | 2.6571 | 2.6570 | -0.4389 | -0.4395 | -0.4392 | +0.0007 | -0.0001 | tabular | neither |
| Bz +12 h | 2.9771 | 2.9778 | 2.9784 | -0.8083 | -0.8091 | -0.8094 | +0.0013 | +0.0006 | tabular | neither |
| Bz +24 h | 3.1203 | 3.1204 | 3.1205 | -0.9387 | -0.9388 | -0.9385 | +0.0001 | +0.0001 | neither | neither |
| Vsw +1 h | 8.5360 | 8.5245 | 8.5299 | 0.9807 | 0.9808 | 0.9808 | -0.0061 | +0.0054 | align_launch | align_fc |
| Vsw +3 h | 14.9969 | 15.3228 | 15.3397 | 0.9424 | 0.9404 | 0.9401 | +0.3428 | +0.0168 | tabular | neither |
| Vsw +6 h | 21.5921 | 22.8263 | 22.4570 | 0.8815 | 0.8727 | 0.8744 | +0.8649 | -0.3693 | tabular | align_launch |
| Vsw +12 h | 32.0214 | 33.9962 | 35.4064 | 0.7496 | 0.7313 | 0.7258 | +3.3849 | +1.4102 | tabular | align_fc |
| Vsw +24 h | 47.4478 | 49.9483 | 50.6471 | 0.5019 | 0.4719 | 0.4541 | +3.1993 | +0.6988 | tabular | align_fc |
| Np +1 h | 0.8763 | 0.8760 | 0.8756 | 0.8484 | 0.8484 | 0.8484 | -0.0007 | -0.0004 | align_launch | align_launch |
| Np +3 h | 1.6604 | 1.6570 | 1.6592 | 0.5400 | 0.5400 | 0.5401 | -0.0011 | +0.0022 | align_launch | align_fc |
| Np +6 h | 2.2899 | 2.2978 | 2.3003 | 0.2450 | 0.2447 | 0.2447 | +0.0104 | +0.0024 | tabular | align_fc |
| Np +12 h | 3.0012 | 2.9981 | 2.9967 | -0.0980 | -0.0957 | -0.0957 | -0.0045 | -0.0015 | align_launch | align_launch |
| Np +24 h | 3.7425 | 3.7550 | 3.7593 | -0.5197 | -0.5171 | -0.5186 | +0.0168 | +0.0043 | tabular | align_fc |

### Covered rows only (descriptive, not a verdict)

The rows the catalogue can actually speak for. The all-rows numbers above dilute any effect on these rows by the coverage fraction, so this table is where a real catalogue effect would be visible; it does not decide the verdict.

| Task | Covered test rows | MAE point est. | MAE launch | delta | R2 point est. | R2 launch |
|---|---|---|---|---|---|---|
| \|B\| +1 h | 8,454 | 0.5746 | 0.5746 | -0.0000 | 0.9249 | 0.9250 |
| \|B\| +3 h | 8,448 | 1.1049 | 1.1049 | +0.0000 | 0.7409 | 0.7408 |
| \|B\| +6 h | 8,443 | 1.5976 | 1.5987 | +0.0011 | 0.4788 | 0.4776 |
| \|B\| +12 h | 8,433 | 2.1923 | 2.1980 | +0.0057 | 0.0355 | 0.0364 |
| \|B\| +24 h | 8,350 | 2.8481 | 2.9059 | +0.0578 | -0.3189 | -0.3575 |
| Bz +1 h | 8,454 | 1.7046 | 1.7046 | -0.0001 | 0.5008 | 0.5009 |
| Bz +3 h | 8,448 | 2.5222 | 2.5226 | +0.0004 | 0.0093 | 0.0094 |
| Bz +6 h | 8,443 | 3.0030 | 3.0026 | -0.0005 | -0.3335 | -0.3333 |
| Bz +12 h | 8,433 | 3.4009 | 3.4005 | -0.0004 | -0.7577 | -0.7571 |
| Bz +24 h | 8,350 | 3.5719 | 3.5723 | +0.0005 | -0.8464 | -0.8472 |
| Vsw +1 h | 8,454 | 9.3786 | 9.4007 | +0.0221 | 0.9780 | 0.9780 |
| Vsw +3 h | 8,448 | 17.0175 | 17.1553 | +0.1378 | 0.9290 | 0.9279 |
| Vsw +6 h | 8,443 | 25.6689 | 25.5016 | -0.1673 | 0.8448 | 0.8430 |
| Vsw +12 h | 8,433 | 37.6498 | 40.7475 | +3.0977 | 0.6863 | 0.6528 |
| Vsw +24 h | 8,350 | 56.1741 | 59.2390 | +3.0649 | 0.3807 | 0.3074 |
| Np +1 h | 8,454 | 1.0157 | 1.0154 | -0.0003 | 0.8268 | 0.8269 |
| Np +3 h | 8,448 | 1.8897 | 1.8919 | +0.0023 | 0.5453 | 0.5454 |
| Np +6 h | 8,443 | 2.6010 | 2.6054 | +0.0044 | 0.2746 | 0.2743 |
| Np +12 h | 8,433 | 3.3427 | 3.3455 | +0.0028 | -0.1213 | -0.1229 |
| Np +24 h | 8,350 | 4.3115 | 4.3246 | +0.0131 | -0.6328 | -0.6381 |

## Verdict

The verdict names below are the pre-registered stage-18 labels, kept verbatim from stages 34 to 38 so the stages stay comparable. Under the second heading they refer to the **source instant**, not to imagery as such: `keep_image_input` there means the observed launch is materially better than the point estimate.

**Imagery with the observed launch, against the tabular baseline** (material reading, the one to quote):

* **|B|** - `reject_image_input` (0 material win(s), 3 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `reject_image_input` (0 material win(s), 4 material loss(es) of 5 horizons)
* **Np** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)

Across all 20 tasks: **0 material wins, 7 material losses**; largest loss +10.57 % of MAE.

**The source instant, with rows and capacity held fixed** (launch minus point estimate):

* **|B|** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `reject_image_input` (1 material win(s), 2 material loss(es) of 5 horizons)
* **Np** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)

Across all 20 tasks: **1 material wins, 2 material losses**; largest loss +4.15 % of MAE.

So the observed launch moves the point estimate in both directions and comes out behind: with rows, branch and seeds held fixed it improves 1 of 20 tasks by a material amount against the point estimate and loses 2, so no parameter reaches the two-win threshold and nothing is kept - the observed launch is not a better source than the point estimate on these rows. Against the tabular baseline the same arm wins 0 and loses 7.

## What this does and does not establish

It establishes that **the stochastic error in tau is real and is not what was missing**: the launch instant is material on 1 of 20 tasks with capacity held fixed, with 2 material losses, but the wins do not cluster on a parameter, so the two-win threshold is not reached and the image input remains rejected against the tabular baseline.

It does **not** establish that imagery cannot help in principle, and it does not close the content question: this stage changes *which* frame is read, not *what* the frame contains. Two limits remain untouched:

1. **Coverage.** The catalogue speaks for a minority of rows. A null result here is a statement about the rows ENLIL can be associated with, and about the fallback rows only insofar as they are identical to `align_fc`.
2. **Content.** After cadence, window, resolution, centring and launch time have each been tested, the remaining candidate reason is the input itself: full-disk 193 and 211 A block means may not carry usable signal for L1 solar wind at 1-24 h. That is a claim about the features and is still an inference, not a measurement.

## Reproduction

* `tabular` lands within 7.11e-15 of MAE of stage 38's `tabular` arm over 40 matched fits.
* `align_fc` lands within 3.55e-15 of MAE of stage 38's `align_fc` arm over 40 matched fits.

The anchor was also checked before any fit was spent: `align_fc`'s index agrees with stage 38's `corrected_image_index` on every row of every horizon (0 rows differ). So this build reproduces the previous one where the arms overlap, and `align_launch - align_fc` is a catalogue comparison rather than a re-run of an arm that had quietly drifted.

Kernels run deterministically (`cudnn.deterministic`, `use_deterministic_algorithms(True, warn_only=True)`), as in stages 34 to 38. Both image caches are rebuilt from the raw FITS files when absent and are not committed; they are derived data, not evidence.

## Compute

120 fits, 50.2 min of training, device `cuda`. Median epochs per arm: tabular 10, align_fc 7, align_launch 7. 52,839 test rows per task feed the bootstrap.
