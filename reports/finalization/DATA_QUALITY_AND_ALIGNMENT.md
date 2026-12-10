# Phase 6 — Data Quality & Scientific Validation (2026-12-09)

Executed probes (read-only): `audit/probe1.py`, `audit/probe_dq.py`, FITS-header and
cache-recomputation checks. No raw data was modified.

## A. OMNIWeb — PASS
- 140,496 hourly rows, 2010-01-01 00:00 → 2026-01-10 23:00 UTC; monotonic; **0 duplicate
  timestamps; 0 gaps > 1 h** (max step exactly 1 h).
- NaN rates: Vsw 0.51 %, Np 1.00 %, |B| 0.25 %, Bz 0.27 %, T 0.63 %, pressure 1.01 %.
- Fill values: exact sentinel counts `== ±9999` are **0** in all core variables;
  no ≤ 0 values in Vsw/Np/|B| (Bz legitimately signed). Ranges physical throughout.
- Units match OMNIWeb hourly documentation: km/s, cm⁻³, nT, nT (GSM Bz), K, nPa, dimensionless.
- Geomagnetic indices (Kp 0–9, Dst −406…77 nT, 0 % NaN) exist in the file but are
  **excluded from model inputs** (DEC-005); their expected availability lag (same-hour
  summaries published later) is a further reason to exclude them.

## B. SDO/AIA images — PASS with one LOW warning
- Raw daily synoptic FITS: 5,662 (193 Å) + 5,638 (211 Å) files; Rice-compressed
  1024×1024 `COMPRESSED_IMAGE` HDU; HDU-1 headers verified on samples across the corpus:
  `WAVELNTH` = 193/211 angstrom, `DATE-OBS` present (e.g. 2010-05-23T00:00:00.63),
  `EXPTIME` ≈ 2.90 s, `TELESCOP`/`INSTRUME` = SDO/AIA, TAN projection with CRPIX 512.5.
- Daily cache: 5,625 unique dates 2010-05-13 → 2025-12-31, channels [193, 211],
  no NaNs; 63 date gaps > 1 day (max 9 days — instrument/data gaps, handled by
  causal join rules downstream).
- **Cache provenance verified empirically:** 64×64 block means recomputed from raw
  1024×1024 FITS (16×16 pixel blocks) for 2010-05-23 and 2018-11-24 (193 Å) match the
  cached float16 values with correlation **0.99999996**, mean |Δ| ≤ 0.051 DN.
- float16 impact (AUD-01): storage rounding ≤ 2⁻¹¹ relative (≈0.05 %); measured mean
  |Δ| ≤ 0.05 DN against float64 recomputation — **immaterial** vs pixel dynamic range
  (median 74.6, max 12,176 DN). No cache replacement warranted; float32 recommended
  only for future rebuilds. The cache builder script itself is not in the v2 chain
  (consumers only) — provenance is empirical, recorded here.
- Temporal alignment with OMNI: stage-47 causal join (latest frame ≤ t, max age 24 h;
  test coverage 98.2 %, median age 12.0 h).

## C. CME catalogues — PASS with documented label uncertainty
- CDAW: 42,342 events, 0 duplicate `cme_id`; linear speed NaN 0.27 %, width 0 %,
  position angle NaN 2.41 %; halo flag retained as catalogue-native.
- DONKI cross-check (DEC-041, executed artefact `exp_18_cdaw_donki/crosscheck.json`):
  CDAW 24,191 vs DONKI 9,003 in-window; 8,129 matched within ±6 h (median |Δt| 0.20 h);
  Jaccard 0.324. Speeds: median |Δv| 97 km/s (22 % relative), Spearman ρ = 0.70,
  46 % within 20 %. Halo (60° half-angle): agreement 76.4 % but **κ = 0.059** —
  the catalogues' halo calls agree barely beyond chance (dominated by CDAW-only
  detections: 16,062 vs 874 DONKI-only). Conclusion stands: CDAW is the label source,
  DONKI is corroboration only; neither is treated as ground truth, and Task-C label
  uncertainty from the halo proxy is a stated limitation.
- Matched associations: 623 rows; v_icme/transit complete, `dst_min` 614/623,
  acceleration 617/623; direction/ambiguity flags retained.

## D. Temporal alignment across datasets
| Pair | Rule (verified) |
|---|---|
| OMNI → targets | target(t+h) = OMNI value at t+h; empirical check 0/2000 mismatches (probe 2) |
| AIA → OMNI rows | latest frame at-or-before issue time; stage-47 max age 24 h; stage-18 gate uses propagation-delay alignment (latest frame ≤ t − 1AU/v) |
| CME catalogue → L1 rows | stage-23 in-transit features from predicted arrival windows (causal); event-level tasks use eruption-time catalogue quantities only |
| Coronagraph → events | frames joined by observation time within DEC-072 windows; test coverage 0/89 (see recovery spec) |
| Arrival labels | Richardson–Cane documented associations only for primary set (DEC-008); geometric-window set is sensitivity analysis |

Time semantics distinguished throughout: CME first-appearance (LASCO) ≠ eruption onset
(uncertain, not used as exact time) ≠ L1 arrival (ICME start) ≠ Dst minimum time.
All timestamps UTC.

## Verdict
Datasets are internally consistent, correctly unitised and causally aligned everywhere
checked. Remaining items are availability limits (Phase 5 spec), not quality defects:
AIA-6h corpus absent, coronagraph test coverage zero, STEREO not held.
