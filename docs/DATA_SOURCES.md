# DATA SOURCES

Every dataset used by the v2 pipeline, with its provenance and the preprocessing applied. Nothing here is synthesised; where a source is absent this is stated explicitly.

| Dataset | Local path | Coverage | Cadence | Rows | Role | Status |
|---|---|---|---|---|---|---|
| OMNI hourly (cleaned) | `data/raw/SDO_AIA_Daily_Dataset/raw/Omniweb/processed/omni_2010_2026_clean.parquet` | 2010-01-01 → 2026-01-10 | 1 h | 140,496 | Drivers and targets | `[VERIFIED-DATA]` |
| CDAW CME catalogue | `data/raw/cme/cme_catalog.parquet` | 1996-01-11 → 2026-07-31 | event | 42,342 | Occurrence labels, parameter targets | `[VERIFIED-DATA]` |
| Richardson–Cane ICME matches | `data/raw/cme/matched_events.parquet` | 1996-05-27 → 2026-07-03 | event | 623 | Arrival labels (Tier 2) | `[VERIFIED-DATA]` |
| SDO/AIA daily synoptic FITS | `data/raw/SDO_AIA_Daily_Dataset/raw/SWP_193`, `SWP_211` | 2010-05-13 → 2025-12-31 | 24 h | 11,300 | Tier-2 imagery | `[VERIFIED-DATA]` |
| AIA summary statistics | `data/processed/aia_features.parquet` | 2010-05-13 → 2025-12-31 | 24 h | 5,675 days | Tier-2 features | `[VERIFIED-DATA]` |
| SDO/AIA 6 h synoptic FITS (DEC-037) | `data/raw/SDO_AIA_Daily_Dataset/raw/SWP_193_6h`, `SWP_211_6h` | 2010-05-13 → 2024-11-24 | 6 h | 41,899 verified / 47.5 GB (383 archive-gap, 573 failed — see manifest) | Higher-cadence Tier-2 imagery (acquisition only, no reported result) | `[VERIFIED-DATA]` |
| DONKI CME catalogue | `data/raw/donki/CME` | 2010-01-01 → 2026-01-10 | event | 9,003 records / 98 chunks | Cross-check of CDAW | `VERIFIED-DATA` |

### DONKI acquisition (DEC-012 → DEC-039)

Acquired with a registered NASA API key under DEC-012's pre-approved escalation, executed as DEC-039. The window 2010-01-01 → 2026-01-10 is fetched in 98 chunks of at most 60 inclusive days (the API's hard limit), stored as one JSON file per chunk under `data/raw/donki/CME/` with a manifest at `data/raw/donki/download_manifest_donki.csv`.

Result: **98/98 chunks verified**, **9,003 CME records** totalling **21.5 MB**.

The key is read from the `NASA_API_KEY` environment variable only and is never written to any file: DONKI carries it as an `api_key` query parameter, so the manifest stores keyless URLs and every recorded error string is scrubbed. Acquisition only — the reported results consume DONKI only through the CDAW cross-check below.

The cross-check itself (DEC-041, stage 31) matched **8,129** pairs within ±6 h against 24,191 CDAW and 9,003 DONKI records (Jaccard 0.324); speeds agree with median |Δv| 97.0 km/s (ρ 0.703) and the halo labels only beyond chance (κ 0.059). Neither catalogue is treated as ground truth.

## OMNI preprocessing already applied upstream

* duplicate CSV headers removed on load (audit MAJ-3),
* rows sorted, duplicate timestamps dropped (0 duplicates found),
* no fill sentinels remain: a scan for 999.9 / 9999.9 / 99999.9 / 999999.9 found **zero** hits, so no value was deleted on that basis,
* physically extreme values are **flagged, not deleted** (`results/exp_01_dataset/data_quality_omni.json`),
* missing values are left as NaN and handled by the model (LightGBM) or by median imputation fitted on the training split only (Ridge, SVR).

## Excluded by design

Kp, Kp×10, Dst, Ap and Ae are magnetospheric *responses* to the solar wind, not drivers. They are excluded from the default feature set (DEC-005) and appear only in the ablation `results/exp_08_geomag_ablation/`.
