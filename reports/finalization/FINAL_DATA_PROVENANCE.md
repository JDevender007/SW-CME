# Phase 4 — Final Data Provenance & Coverage (2026-12-11)

Executed manifest/file probes (read-only). No downloads performed in this phase.

## OMNIWeb — PASS
140,496 hourly rows 2010-01-01→2026-01-10, monotonic UTC, 0 duplicates, 0 gaps > 1 h;
no ±9999 sentinels in core variables; NaN 0.25–1.01 % by variable (Phase 6 detail in
`DATA_QUALITY_AND_ALIGNMENT.md`). Provenance: `omni_2010_2026_clean.parquet` under the
SDO daily-dataset tree; split contract `configs/splits.yaml` v1.

## AIA daily (193/211) — PASS
11,315 manifest rows (11,299 verified, 16 failed), 12.83 GiB expected volume;
cache 5,625 days (2010-05-13→2025-12-31) re-verified against raw FITS this finalization
(corr 0.99999996; float16 effect ≤0.05 DN — immaterial).

## AIA 6-hourly — NOT AVAILABLE (manifest intact)
45,776 rows (22,888 per channel), 2010-05-13→2026-01-10, **45,263 verified +
513 missing** at acquisition; expected volume **51.40 GiB** (sum of manifest
`expected_size`; verified rows' actual == expected for every row). Missing files are
spread across years (2016: 84, 2010: 83, 2014: 78, rest ≤ 32/yr) — original acquisition
gaps (JSOC synoptic outages), not a contiguous block. Files themselves are absent from
disk (retention removal); see `AIA_RECOVERY_PLAN.md`.

## LASCO C2/C3 — PASS (complete series, gaps characterised)
11,708 daily targets 2010-01-01→2026-01-10 (5,854 per instrument):
C2 5,626 verified + 228 gap; C3 5,628 verified + 226 gap; **4.58 GiB verified bytes**;
every verified file SHA-256-rechecked this finalization (11,254 files, 0 problems).
Gap concentration: **2019** (C2 75 / C3 72 — SOHO safeholds/conjunction season),
2021 (38/38), 2011–2013 (14–44/instrument-year), sparse elsewhere.
**Effect on frozen evaluation samples:** gaps are recorded targets with no frame within
12 h; coverage joins (DEC-072, 48 h max age) already account for them — primary test
coverage 77/89 (C2), 76/89 (C3), both-covered 76/89. The 12 uncovered test events fall
in gap-adjacent windows; no evaluation sample silently uses a stale or fabricated frame.

## STEREO COR1/COR2 A+B — PASS (event windows)
2,350 targets (177 primary events × instruments × offsets 0/+6/+12/+24/+48 h):
A-COR1 788 verified / 97 gap, A-COR2 793 / 92, B-COR1 254 / 36, B-COR2 288 / 2;
2,123 files SHA-256-verified, 0 duplicate image_ids per instrument.
Gaps are uniform across offsets (42–48 per offset) and years (2010–2026);
170/177 events have ≥1 verified frame, 130 fully covered. Frozen-sample impact:
event-time join coverage 17/89 test (NOT ESTIMABLE, DEC-094); windowed join 83/89
(DEC-096) — the 6 uncovered evaluable-subset events are gap-driven, itemised in
`stereo_coverage_by_event.csv`.

## CDAW / DONKI provenance — PASS with label-uncertainty caveat
CDAW 42,342 events (0 duplicate IDs); DONKI 9,003 records cross-check only
(matched 8,129/±6 h, speed median |Δ| 97 km/s, halo κ = 0.059 @60° — catalogues
disagree on halo calls; CDAW retained as label source with the disagreement
documented, neither treated as ground truth).

## Timestamp alignment (summary)
All joins causal with recorded max-age rules (DEC-072 48 h; stage-47 AIA 24 h;
stage-18 propagation-delay alignment); empirical target check 0/2,000 mismatches.
Full detail: `LEAKAGE_AND_VALIDATION_AUDIT.md`, `DATA_QUALITY_AND_ALIGNMENT.md`.

## Verdict
Provenance **PASS** for every held dataset; the only unavailable items are the
AIA 6-hourly files themselves (manifest-complete, acquisition plan ready).
