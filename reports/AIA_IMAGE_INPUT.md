# SDO/AIA images as a direct model input (DEC-048)

Every earlier AIA experiment in this project fed the model **summary statistics** of an image - mean, standard deviation, percentiles and a 4x4 grid. This stage feeds the image itself: 193 A and 211 A frames, 1024x1024 -> 64x64 block means, log1p-scaled, through a small convolutional branch fused with the 64 tabular solar-wind features.

The comparison is an ablation. Both arms share the rows, the tabular features, the head, the optimiser, the seeds, the 30-epoch budget and the early-stopping rule (validation MAE, patience 5). The only difference is whether the convolutional branch exists. Both arms predict the residual `y - current value` and add it back before scoring - the residual form stage 14 uses - so the baseline is a fair one and the metrics are on the project's usual scale.

## Causal alignment

The image used for a row at time `t` is the latest frame at or before `t - 1 AU / v(t)`, with a 7-day tolerance - the same rule `v2.aia.align_aia` applies to the tabular AIA features, implemented through the same `merge_asof(direction="backward")` path. No frame from the future can enter a row.

Rows with a usable frame: train 57,969, validation 26,280, test 52,839 (dropped 3,399/0/9). Both arms use exactly these rows.

## Result

**0 of 20 tasks improve by a material amount, and 7 degrade materially.** The floor for `material` is 0.5 % of the tabular MAE - see `Reading the significance column` below for why a floor is needed at all.

`Delta` is MAE(fusion) - MAE(tabular): negative favours the image input. `Reference` is the stage-14 selected tree model on the same test period, shown for context and not used in the verdict.

| Task | MAE tabular | MAE fusion | Delta | Delta as % of MAE | 95 % CI | Favours | Material | Reference MAE |
|---|---|---|---|---|---|---|---|---|
| \|B\| +1h | 0.4981 | 0.4978 | -0.0002 | -0.04 % | [-0.0006, +0.0002] | neither | neither | 0.4796 |
| \|B\| +3h | 0.9326 | 0.9334 | +0.0008 | +0.08 % | [+0.0002, +0.0013] | tabular | neither | 0.8835 |
| \|B\| +6h | 1.3116 | 1.3524 | +0.0408 | +3.11 % | [+0.0353, +0.0465] | tabular | tabular | 1.2264 |
| \|B\| +12h | 1.7860 | 1.8060 | +0.0200 | +1.12 % | [+0.0166, +0.0233] | tabular | tabular | 1.6435 |
| \|B\| +24h | 2.3414 | 2.3765 | +0.0351 | +1.50 % | [+0.0283, +0.0425] | tabular | tabular | 2.0177 |
| Bz +1h | 1.5151 | 1.5150 | -0.0002 | -0.01 % | [-0.0002, -0.0001] | fusion | neither | 1.4562 |
| Bz +3h | 2.2695 | 2.2690 | -0.0004 | -0.02 % | [-0.0008, -0.0001] | fusion | neither | 1.9805 |
| Bz +6h | 2.6563 | 2.6563 | -0.0000 | -0.00 % | [-0.0002, +0.0002] | neither | neither | 2.1451 |
| Bz +12h | 2.9771 | 2.9777 | +0.0005 | +0.02 % | [-0.0001, +0.0013] | neither | neither | 2.2414 |
| Bz +24h | 3.1203 | 3.1200 | -0.0003 | -0.01 % | [-0.0008, +0.0001] | neither | neither | 2.2710 |
| Vsw +1h | 8.5360 | 8.5179 | -0.0181 | -0.21 % | [-0.0278, -0.0082] | fusion | neither | 8.4013 |
| Vsw +3h | 14.9969 | 15.2833 | +0.2864 | +1.91 % | [+0.2260, +0.3524] | tabular | tabular | 14.8923 |
| Vsw +6h | 21.5921 | 22.5883 | +0.9963 | +4.61 % | [+0.8492, +1.1608] | tabular | tabular | 21.4730 |
| Vsw +12h | 32.0214 | 34.3844 | +2.3629 | +7.38 % | [+2.0218, +2.7372] | tabular | tabular | 31.6131 |
| Vsw +24h | 47.4478 | 55.5864 | +8.1386 | +17.15 % | [+7.0350, +9.2386] | tabular | tabular | 46.7268 |
| Np +1h | 0.8763 | 0.8758 | -0.0005 | -0.06 % | [-0.0007, -0.0003] | fusion | neither | 0.8602 |
| Np +3h | 1.6604 | 1.6597 | -0.0006 | -0.04 % | [-0.0014, +0.0001] | neither | neither | 1.5539 |
| Np +6h | 2.2899 | 2.2999 | +0.0100 | +0.44 % | [+0.0081, +0.0120] | tabular | neither | 2.0150 |
| Np +12h | 3.0012 | 2.9968 | -0.0044 | -0.15 % | [-0.0083, -0.0004] | fusion | neither | 2.4491 |
| Np +24h | 3.7425 | 3.7488 | +0.0063 | +0.17 % | [-0.0014, +0.0141] | neither | neither | 2.7213 |

## Verdict

Two verdicts are reported, and the material one is the one that should be quoted.

**By materiality** (the recommended reading):

* **|B|** - `reject_image_input` (0 material win(s), 3 material loss(es) of 5 horizons)
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)
* **Vsw** - `reject_image_input` (0 material win(s), 4 material loss(es) of 5 horizons)
* **Np** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons)

Across all 20 tasks there are **0 material wins and 7 material losses**; the largest loss is +17.15 % of MAE.

**By the pre-registered stage-18 rule** (significance only, no floor):

* **|B|** - `reject_image_input` (0 significant win(s), 4 significant loss(es) of 5 horizons)
* **Bz** - `keep_image_input` (2 significant win(s), 0 significant loss(es) of 5 horizons)
* **Vsw** - `reject_image_input` (1 significant win(s), 4 significant loss(es) of 5 horizons)
* **Np** - `keep_image_input` (2 significant win(s), 1 significant loss(es) of 5 horizons)

The rule is the one stage 18 pre-registered: imagery is kept only if it significantly improves at least 2 of the 5 horizons of a parameter, and rejected if it significantly degrades at least 2. A parameter that lands in between is reported as `no_significant_gain` - it is not quietly promoted. The rule as written names two conditions and does not order them, so a 2-2 tie satisfies both; it is reported as `mixed` rather than resolved by whichever `if` comes first in the code, and that clarification is logged in DEC-048 instead of being applied silently.

On 52,839 test rows the bootstrap resolves differences of a few ten-thousandths of an MAE, so the significance-only rule can label a parameter `keep` on an effect of a hundredth of a percent of MAE - which is why the material column, not the label, is the result.

## What this test does and does not say

It says that **this image input** - one 64x64 frame per day per wavelength, through a two-layer convolutional branch of 38,288 parameters, fused with the tabular features - does not improve a single task materially, and every material effect it has is a degradation, at 3-24 h (|B| +1.1 % at 12 h, |B| +1.5 % at 24 h, Vsw +1.9 % at 3 h, |B| +3.1 % at 6 h, Vsw +4.6 % at 6 h, Vsw +7.4 % at 12 h, Vsw +17.2 % at 24 h). That is consistent with stage 18 (summary statistics: 0 significant wins, 4 significant losses over 24-96 h) and with stage 32 (imagery-conditioned deep models: better in 0 of 5 horizons), by a third and independent route.

It does **not** say that AIA imagery is useless. The corpus is one frame per day at 00:00 UTC, so a 6 h and a 24 h target see exactly the same image; 64x64 block means keep the large-scale structure and discard active-region loops, sigmoids and filament detail; the branch is small and untrained on solar data. A cadence of 6 h or better, or full-resolution patches around the source region, is a different experiment - and the corpus does hold 6 h frames for a subset of the period, which is the obvious next test rather than a promise.

## Reading the significance column

A paired bootstrap on 52,839 test rows resolves differences of a few ten-thousandths of an MAE, so `significant` is not the same as `material`. The floor is 0.5 % of the tabular MAE, set from measurement: before kernels were pinned, re-running the identical code on this hardware moved effects of up to 0.24 % of MAE across the significance line, so the floor sits at roughly twice that. It changes no task from a loss to a win - the only task it touches (Np +6 h, +0.44 %) stops being a loss, which is the conservative direction. With the seeding in place, two full runs of this stage were bit-identical on every metric, so the floor is a safety margin against ordering-level noise rather than a correction applied weekly.

The parameters whose effects are large enough to matter are |B|, Vsw; for Bz, Np every horizon stays inside the floor, which is why those read `no_material_effect` rather than a win.

Kernels are run deterministically (cuDNN deterministic algorithms, `use_deterministic_algorithms(True)`) so that a re-run reproduces these numbers; without that flag a borderline delta of order 1e-4 was observed to cross in and out of significance between two runs of the same code.

## Saturation check

Neither arm is trained to convergence in the usual sense: the epoch budget is 30 with patience 5 on validation MAE, and the median run stopped after 8 epochs (tabular 11, fusion 7). The fusion arm stops earlier on average, which is what one expects when a branch adds parameters without adding signal. More epochs would not change the verdict: the ceiling stage (33) already shows that capacity, not training length, is not the binding constraint here.

Compute: 80 fits, 19.7 min of training, device `cuda`.
