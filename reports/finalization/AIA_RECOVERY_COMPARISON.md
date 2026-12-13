# AIA 6-hourly recovery comparison (DEC-113)

Generated 2026-12-13 19:11 by `scripts/autopilot_aia_recovery.py`.

## Corpus validation (DEC-113 step 1)

- Manifest rows: 45,776
- Files present with manifest-exact size: 45,184
- Size mismatches: 0
- Absent (recorded gaps, incl. the 513 originally-missing rows): 592
- Resume passes beyond the initial download: 0
- Pre-recovery snapshot (outside tree): `E:\VSSC_Project\_aia_recovery_snapshot`

## Regeneration (DEC-113 steps 3-5)

Stages 35-42 were re-run in place against the recovered corpus (the 6-hourly cache was rebuilt by stage 35). Stage 43 was NOT re-run: the DEC-064 seven-channel daily corpus is absent from disk (only download_manifest_channels.csv survives), so exp_30 is carried over from the committed record. Verdict of `scripts/compare_results.py --tolerance 1e-12` over exp_22..exp_30:

DRIFT beyond tolerance: per DEC-113 the committed artefacts and reports were restored from HEAD unchanged; the regenerated cells did not replace the record. The differing cells are classified in the raw compare output alongside this report.

Full compare output: `reports/finalization/AIA_RECOVERY_COMPARE_RAW.txt`.

## Daily (1 frame/day) vs 6-hourly (4 frames/day): stage 35 cadence ablation

One frame per day (daily corpus) against four frames per day (6-hourly corpus), same rows, same fusion branch, same seeds - only the selected frame differs (DEC-049). Caches: daily 5,625 frames, 6-hourly 22,501 frames. Rows kept: train 57,969, val 26,280, test 52,839.

| Task | MAE tabular (no image) | MAE daily (1/day) | MAE 6-hourly (4/day) | 6h - daily | 95% CI | Significant | Material vs daily |
|---|---|---|---|---|---|---|---|
| \|B\| +1 h | 0.4981 | 0.4978 | 0.4979 | +0.0001 | [-0.0001, +0.0002] | False | neither |
| \|B\| +3 h | 0.9326 | 0.9334 | 0.9339 | +0.0005 | [+0.0003, +0.0007] | True | neither |
| \|B\| +6 h | 1.3116 | 1.3524 | 1.3213 | -0.0311 | [-0.0360, -0.0264] | True | six_hourly |
| \|B\| +12 h | 1.7860 | 1.8060 | 1.8001 | -0.0060 | [-0.0074, -0.0045] | True | neither |
| \|B\| +24 h | 2.3414 | 2.3765 | 2.3680 | -0.0085 | [-0.0154, -0.0017] | True | neither |
| Bz +1 h | 1.5151 | 1.5150 | 1.5150 | +0.0000 | [-0.0000, +0.0001] | False | neither |
| Bz +3 h | 2.2695 | 2.2690 | 2.2691 | +0.0000 | [-0.0002, +0.0002] | False | neither |
| Bz +6 h | 2.6563 | 2.6563 | 2.6581 | +0.0019 | [+0.0010, +0.0028] | True | neither |
| Bz +12 h | 2.9771 | 2.9777 | 2.9777 | +0.0001 | [-0.0005, +0.0007] | False | neither |
| Bz +24 h | 3.1203 | 3.1200 | 3.1203 | +0.0003 | [-0.0003, +0.0008] | False | neither |
| Vsw +1 h | 8.5360 | 8.5179 | 8.5191 | +0.0013 | [-0.0046, +0.0068] | False | neither |
| Vsw +3 h | 14.9969 | 15.2833 | 15.3100 | +0.0268 | [-0.0071, +0.0592] | False | neither |
| Vsw +6 h | 21.5921 | 22.5883 | 22.5018 | -0.0866 | [-0.1565, -0.0202] | True | neither |
| Vsw +12 h | 32.0214 | 34.3844 | 34.4658 | +0.0814 | [-0.1164, +0.2880] | False | neither |
| Vsw +24 h | 47.4478 | 55.5864 | 50.3093 | -5.2771 | [-6.0143, -4.5433] | True | six_hourly |
| Np +1 h | 0.8763 | 0.8758 | 0.8757 | -0.0002 | [-0.0002, -0.0001] | True | neither |
| Np +3 h | 1.6604 | 1.6597 | 1.6578 | -0.0020 | [-0.0025, -0.0014] | True | neither |
| Np +6 h | 2.2899 | 2.2999 | 2.2999 | -0.0000 | [-0.0015, +0.0014] | False | neither |
| Np +12 h | 3.0012 | 2.9968 | 2.9962 | -0.0006 | [-0.0026, +0.0014] | False | neither |
| Np +24 h | 3.7425 | 3.7488 | 3.7581 | +0.0093 | [-0.0031, +0.0224] | False | neither |

**6-hourly (4/day) vs daily (1/day):** 2 material win(s), 0 material loss(es) of 20 tasks (material = |delta| >= 0.5 % of the reference MAE).
* \|B\|: `no_material_effect` (1w/0l)
* Bz: `no_material_effect` (0w/0l)
* Vsw: `no_material_effect` (1w/0l)
* Np: `no_material_effect` (0w/0l)

**6-hourly (4/day) vs tabular (no image):** 0 material win(s), 7 material loss(es) of 20 tasks (material = |delta| >= 0.5 % of the reference MAE).
* \|B\|: `reject_image_input` (0w/3l)
* Bz: `no_material_effect` (0w/0l)
* Vsw: `reject_image_input` (0w/4l)
* Np: `no_material_effect` (0w/0l)

Negative 6h - daily deltas favour the 4-frames/day training. Full stage report: `reports/AIA_IMAGE_CADENCE.md`.
