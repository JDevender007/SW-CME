# Wavelength gate: 193/211 against all seven EUV channels (DEC-066)

Stages 34 to 42 measured every input-side question the 193/211 line could answer and each came back reject or no-gain, leaving wavelength as the one open question (DEC-061, DEC-063). This stage is the measurement DEC-065 requires before another wavelength may enter training.

## Design

One cache holds all seven daily channels in ascending order (`94, 131, 171, 193, 211, 304, 335` A); a timestamp enters it only when every channel has a readable frame, so all three arms see identical frames and identical rows:

* `tabular` - the 64 features, no imagery;
* `fusion2` - the 193/211 planes **sliced out of the same frames**;
* `fusion7` - all seven planes of those frames.

Everything else is held to stage 34: same splits, seeds 42/43, residual target, head, optimiser, 30 epochs, patience 5, batch 512, lr 1e-3, per-channel standardisation fitted on the frames the training rows use, causal alignment `t - 1 AU/v(t)` with the 7-day tolerance, paired moving-block bootstrap (24 h blocks, 2,000 draws) and the 0.5 % materiality floor.

Prerequisite met: the channel manifest holds 28,560 rows (28,319 verified, 241 the archive does not serve, 0 failed), so the measurement runs on the full acquisition (DEC-066).

Rows with a joint frame: train 57,969, validation 26,280, test 52,839 (dropped 3,399/0/9). All three arms use exactly these rows.

## Capacity is pre-excluded

`fusion7` costs 2,000 extra weights (63,121 -> 65,121 parameters, +3.2 %) in the first convolution alone, and DEC-062 already measured a 3.95x-wider branch as reject/no-gain - so a channel win cannot be a capacity win in disguise. The `fusion2` control on identical frames additionally separates channel content from the mere presence of imagery, which stage 34 measured separately.

## The gate: fusion7 against fusion2

`Delta` is MAE(fusion7) - MAE(fusion2): negative favours the extra channels. This comparison alone decides adoption; `Reference` is the stage-14 selected tree model, shown for context.

| Task | MAE fusion2 | MAE fusion7 | Delta | Delta as % | 95 % CI | Favours | Material | Reference MAE |
|---|---|---|---|---|---|---|---|---|
| \|B\| +1 h | 0.4977 | 0.4973 | -0.0004 | -0.07 % | [-0.0005, -0.0002] | fusion7 | neither | 0.4796 |
| \|B\| +3 h | 0.9347 | 0.9391 | +0.0044 | +0.47 % | [+0.0036, +0.0053] | fusion2 | neither | 0.8835 |
| \|B\| +6 h | 1.3199 | 1.3168 | -0.0031 | -0.24 % | [-0.0047, -0.0014] | fusion7 | neither | 1.2264 |
| \|B\| +12 h | 1.8455 | 1.7932 | -0.0523 | -2.83 % | [-0.0601, -0.0449] | fusion7 | fusion7 | 1.6435 |
| \|B\| +24 h | 2.3731 | 2.3518 | -0.0213 | -0.90 % | [-0.0313, -0.0113] | fusion7 | fusion7 | 2.0177 |
| Bz +1 h | 1.5149 | 1.5149 | -0.0001 | -0.00 % | [-0.0001, -0.0000] | fusion7 | neither | 1.4562 |
| Bz +3 h | 2.2691 | 2.2692 | +0.0002 | +0.01 % | [-0.0004, +0.0007] | neither | neither | 1.9805 |
| Bz +6 h | 2.6570 | 2.6566 | -0.0003 | -0.01 % | [-0.0009, +0.0002] | neither | neither | 2.1451 |
| Bz +12 h | 2.9780 | 2.9776 | -0.0004 | -0.01 % | [-0.0012, +0.0004] | neither | neither | 2.2414 |
| Bz +24 h | 3.1210 | 3.1205 | -0.0004 | -0.01 % | [-0.0012, +0.0003] | neither | neither | 2.2710 |
| Vsw +1 h | 8.5339 | 8.5311 | -0.0028 | -0.03 % | [-0.0106, +0.0051] | neither | neither | 8.4013 |
| Vsw +3 h | 15.2754 | 15.4437 | +0.1683 | +1.10 % | [+0.1312, +0.2053] | fusion2 | fusion2 | 14.8923 |
| Vsw +6 h | 22.8238 | 22.8294 | +0.0056 | +0.02 % | [-0.1145, +0.1255] | neither | neither | 21.4730 |
| Vsw +12 h | 33.6206 | 34.2298 | +0.6092 | +1.81 % | [+0.4128, +0.8034] | fusion2 | fusion2 | 31.6131 |
| Vsw +24 h | 52.6344 | 54.9372 | +2.3028 | +4.38 % | [+1.6264, +2.9623] | fusion2 | fusion2 | 46.7268 |
| Np +1 h | 0.8755 | 0.8742 | -0.0013 | -0.15 % | [-0.0015, -0.0011] | fusion7 | neither | 0.8602 |
| Np +3 h | 1.6622 | 1.6541 | -0.0081 | -0.49 % | [-0.0096, -0.0066] | fusion7 | neither | 1.5539 |
| Np +6 h | 2.3011 | 2.3008 | -0.0002 | -0.01 % | [-0.0035, +0.0032] | neither | neither | 2.0150 |
| Np +12 h | 2.9996 | 2.9949 | -0.0047 | -0.16 % | [-0.0074, -0.0018] | fusion7 | neither | 2.4491 |
| Np +24 h | 3.7428 | 3.7610 | +0.0183 | +0.49 % | [+0.0124, +0.0240] | fusion2 | neither | 2.7213 |

## Decision (the DEC-065 gate)

**Partial: |B| passes the gate, but fewer than two of four parameters do, so the probe as a whole does not succeed (DEC-066).** The channels enter training only for the parameter that kept, if at all.

Per parameter, material verdicts on `fusion7 against fusion2`:

* **|B|** - `keep_image_input` (2 material win(s), 0 material loss(es) of 5 horizons); significance only: `keep_image_input`
* **Bz** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons); significance only: `no_significant_gain`
* **Vsw** - `reject_image_input` (0 material win(s), 3 material loss(es) of 5 horizons); significance only: `reject_image_input`
* **Np** - `no_material_effect` (0 material win(s), 0 material loss(es) of 5 horizons); significance only: `keep_image_input`

Across all 20 tasks the gate comparison has **2 material wins and 3 material losses** (|B| -2.8 % at 12 h, |B| -0.9 % at 24 h, Vsw +1.1 % at 3 h, Vsw +1.8 % at 12 h, Vsw +4.4 % at 24 h).

The rule is pre-registered in DEC-066: per parameter the channels enter training only on `keep_image_input`, are forbidden by `reject_image_input`, and are not admitted by `mixed` or `no_material_effect`; the probe succeeds as a whole at two of four parameters. Nothing about the rule is chosen after seeing the numbers.

## Context (never used for adoption)

* `fusion7 against tabular` - **|B|** `no_material_effect`; **Bz** `no_material_effect`; **Vsw** `reject_image_input`; **Np** `no_material_effect`.
* `fusion2 against tabular` (the row-set control: stage 34's comparison repeated on the joint-frame rows) - **|B|** `reject_image_input`; **Bz** `no_material_effect`; **Vsw** `reject_image_input`; **Np** `no_material_effect`.

The row-set control matters because these rows are a subset of stage 34's (a timestamp needs all seven channels): if `fusion2 against tabular` moved materially here, the restriction itself would be doing work and the gate would need that read first.

## Reading the significance column

On 52,839 test rows a paired bootstrap resolves differences of a few ten-thousandths of an MAE, so `significant` is not the same as `material`. The floor is 0.5 % of the base-arm MAE, set from measurement before kernels were pinned (re-running identical code moved effects of up to 0.24 % of MAE across the significance line), which is why the material column decides adoption and the significance-only verdicts are reported beside it rather than instead of it.

Kernels run deterministically (cuDNN deterministic algorithms, `use_deterministic_algorithms(True)`) so a re-run reproduces these numbers.

Compute: 120 fits, 101.7 min of training, device `cuda`.

Artefacts: `results/exp_30_aia_channels/aia_channels.csv` (one row per task x arm x seed), `results/exp_30_aia_channels/aia_channels.json` (comparisons, verdicts, adoption). Pre-registration: `docs/DECISION_LOG.md` DEC-066; scope lock: DEC-065; acquisition: DEC-064.

_End of report. Regenerate with `python scripts/43_aia_channels.py`._
