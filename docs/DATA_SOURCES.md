# DATA SOURCES

Every dataset used by the v2 pipeline, with its provenance and the preprocessing applied. Nothing here is synthesised; where a source is absent this is stated explicitly.

| Dataset | Local path | Coverage | Cadence | Rows | Role | Status |
|---|---|---|---|---|---|---|
| OMNI hourly (cleaned) | `data/raw/SDO_AIA_Daily_Dataset/raw/Omniweb/processed/omni_2010_2026_clean.parquet` | 2010-01-01 → 2026-01-10 | 1 h | 140,496 | Drivers and targets | `[VERIFIED-DATA]` |
| CDAW CME catalogue | `data/raw/cme/cme_catalog.parquet` | 1996-01-11 → 2026-07-31 | event | 42,342 | Occurrence labels, parameter targets | `[VERIFIED-DATA]` |
| Richardson–Cane ICME matches | `data/raw/cme/matched_events.parquet` | 1996-05-27 → 2026-07-03 | event | 623 | Arrival labels (Tier 2) | `[VERIFIED-DATA]` |
| SDO/AIA daily synoptic FITS | `data/raw/SDO_AIA_Daily_Dataset/raw/SWP_193`, `SWP_211` | 2010-05-13 → 2025-12-31 | 24 h | 11,300 | Tier-2 imagery | `[VERIFIED-DATA]` |
| AIA summary statistics | `data/processed/aia_features.parquet` | 2010-05-13 → 2025-12-31 | 24 h | 5,675 days | Tier-2 features | `[VERIFIED-DATA]` |
| DONKI | — | — | — | — | Cross-check of CDAW | `[NOT-AVAILABLE]` |

### Why DONKI is absent

The NASA CME API requires an explicit start and end date per request and enforces a quota of 30 requests per hour and 50 per day on the public `DEMO_KEY`. Covering 2010–2026 at the maximum window per request needs roughly 200 requests, which cannot be completed inside one quota period. The acquisition is recorded as blocked in DEC-012 rather than attempted with an unreliable partial year range, so the CDAW catalogue is used alone. This is a stated limitation of the occurrence labels.

## OMNI preprocessing already applied upstream

* duplicate CSV headers removed on load (audit MAJ-3),
* rows sorted, duplicate timestamps dropped (0 duplicates found),
* no fill sentinels remain: a scan for 999.9 / 9999.9 / 99999.9 / 999999.9 found **zero** hits, so no value was deleted on that basis,
* physically extreme values are **flagged, not deleted** (`results/exp_01_dataset/data_quality_omni.json`),
* missing values are left as NaN and handled by the model (LightGBM) or by median imputation fitted on the training split only (Ridge, SVR).

## Excluded by design

Kp, Kp×10, Dst, Ap and Ae are magnetospheric *responses* to the solar wind, not drivers. They are excluded from the default feature set (DEC-005) and appear only in the ablation `results/exp_08_geomag_ablation/`.
