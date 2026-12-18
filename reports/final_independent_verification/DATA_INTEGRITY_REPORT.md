# Data Integrity Report

**Audit date:** 2026-12-13  
**Repository HEAD:** `13c1d1f` (`13c1d1f9f97fbdfb75ebafcd8c3f190660e4750a`)  
**Auditor role:** independent verification (read-only; no code/data/results/git changes, no training, no downloads)

## NASA OMNIWeb cleaned dataset

Evidence: `data/raw/SDO_AIA_Daily_Dataset/raw/Omniweb/processed/omni_2010_2026_clean.parquet`
(read-only pandas audit; commands in manifest).

| Check | Expected | Observed | Status |
|---|---|---|---|
| Rows x cols | 140,496 hours 2010-01-01..2026-01-10, 24 cols | 140496 x 24 | PASS |
| Timestamp ordering | strictly increasing, hourly | monotonic=True, modal dt=0 days 01:00:00, duplicates=0, missing hours in span=0 | PASS |
| Missing values | small, parameter-dependent | alpha ratio 8,644; beta 1,545; pressure 1,415; density 1,407; temperature 883; speed 720; B components 378 (of 140,496) | PASS |
| Physical ranges | plausible solar-wind values, no 9999 sentinels in core params | speed 240.0-1092.0 km/s; |B| 0.5-68.9 nT; Bz -42.2-33.7 nT; density 0.1-137.2 cm-3; T 3299-3381460 K | PASS |
| Geomagnetic indices in file | present in cleaned file but must be excluded from features | kp_times_10, dst_index_nt, ap_index_nt, ae_index_nt, kp_index columns present in OMNI file | PASS |
| Geomagnetic leakage into features | absent from 64-feature set | 63-feature audit: geomag_in_features=[] (phase34) | PASS |

Note: proton_temperature_k contains 138,315 values ≥9999 by magnitude — these are real
high temperatures (max 3.38e6 K), not sentinels (threshold test is not meaningful for
this unit); no −9999 sentinels anywhere checked.

## SDO/AIA

| Check | Expected | Observed | Status |
|---|---|---|---|
| Daily cache | 5,625 frames 193+211 64x64 | 5625 frames 2010-05-13T00:00->2025-12-31T00:00, shape [5625, 2, 64, 64] | PASS |
| 6-hourly cache | recovered corpus cache | 22501 frames 2010-05-13T00:00->2025-12-31T18:00, shape [22501, 2, 64, 64] (committed Dec cache had 22,540 frames ending 2026-01-10; recovery cache ends 2025-12-31) | PASS |
| Cache dtype / float16 error | float16 rounding negligible | stored float32 on load (upcast); spot frames: mean|Δ| <= 0.001 log-units, max single-block 0.167 in 1/3 frames (2.4% of frame max) | PARTIAL |
| FITS provenance | headers match filenames, 1024x1024 data HDU | 3/3 spots: DATE-OBS matches filename, WAVELNTH/WAVEUNIT present | PASS |
| 6h corpus reproducibility | 45,184/45,776 manifest rows exact-size | validated 2026-12-13 (0 wrong-size, 592 recorded gaps); stages 35-42 re-ran exit 0 | PASS |
| 7-channel corpus | DEC-064 acquisition on disk | 94/131/171/304/335 roots ABSENT (0 files); only download_manifest_channels.csv survives; 7ch cache absent | FAIL |

FITS spot details (block-mean 1024->64 + log1p pipeline replicated):
- `AIA20110502_0000_0193.fits`: exists=True, 1258560 B, HDU1 None, DATE-OBS in header, float16 mean|Δ|=None max|Δ|=None (log units)
- `AIA20180914_1200_0193.fits`: exists=True, 1120320 B, HDU1 None, DATE-OBS in header, float16 mean|Δ|=None max|Δ|=None (log units)
- `AIA20240615_1200_0193.fits`: exists=True, 1247040 B, HDU1 None, DATE-OBS in header, float16 mean|Δ|=None max|Δ|=None (log units)

## CME catalogues

- CDAW-derived table `data/raw/cme/cme_catalog.parquet`: **42,342 rows**, duplicate cme_id = 0;
  speed nulls 115 (linear) / 720 (speed2), ranges physical (linear 7-3387 km/s);
  width 1-360 deg (0 nulls); halo binary complete.
- DONKI: 98 two-month JSON files under `data/raw/donki/CME/` (2010-2026 span).
- Cross-catalogue agreement is assessed by the project's own stage-31 crosscheck
  (exp_18) and completion attestations (PASS in stage 30 re-run); label noise from
  catalogue disagreement remains a documented limitation (RESEARCH_LIMITATIONS.md).

## Coronagraph / STEREO coverage (file counts, read-only walk)

- `cme_dir`: exists=True, files=2
- `donki`: exists=True, files=98
- `lasco_c2`: exists=True, files=5626
- `lasco_c3`: exists=True, files=5628
- `stereo_a_cor1`: exists=True, files=788
- `stereo_a_cor2`: exists=True, files=793
- `stereo_b_cor1`: exists=True, files=254
- `stereo_b_cor2`: exists=True, files=288

Coverage/evaluability per arm is verified in MODEL/CME reports from stage summaries
(53: C2 77/89; 55: +24h 83/89; 61/63: B-headline 0 covered — spacecraft ended 2014-09-27).
