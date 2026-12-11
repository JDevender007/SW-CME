# Phase 5 — AIA 6-Hourly Recovery Plan (2026-12-11)

**Status: NOT EXECUTED — awaiting supervisor download approval.** No data was
downloaded in this finalization. This plan is exact enough to execute unchanged.

## What is missing
- Corpus: SDO/AIA synoptic 193 Å + 211 Å at 6-hourly cadence (H0000/H0600/H1200/H1800),
  2010-05-13 → 2026-01-10.
- Manifest `data/raw/SDO_AIA_Daily_Dataset/download_manifest_6h.csv`: 45,776 rows
  (22,888 per channel), **45,263 verified at original acquisition, 513 missing**
  (spread 2010–2026; worst years 2016: 84, 2010: 83, 2014: 78), every row carrying
  filename, channel, date, deterministic JSOC URL, expected and actual byte sizes.
- **Exact storage requirement: 51.40 GiB** (sum of manifest `expected_size`),
  ≈1.17 MB per FITS file (measured on held daily corpus).
- On-disk today: **none** of the 6-hourly files (retention removal, DEC-071/N-20);
  the daily corpus, caches and all three manifests are intact.

## Acquisition (approved-scope, resumable)
Existing downloader `scripts/download_aia_6h.py` (DEC-037) already implements exactly
this: deterministic URLs
`https://jsoc1.stanford.edu/data/aia/synoptic/YYYY/MM/DD/H{HH}00/AIA{YYYYMMDD}_{HH00}_{CH}.fits`,
layout `raw/SWP_{193,211}_6h/...` (segregated from the daily tree so the daily
extraction cannot silently mix cadences), atomic manifest flush, resume-by-verified-row.
Execution:
```
python scripts/download_aia_6h.py --preflight   # availability/size probe, writes nothing
python scripts/download_aia_6h.py               # resumable full pull
```
- Time estimate at sustained throughput: 10 Mbps ≈ 12 h · 50 Mbps ≈ 2.4 h · 100 Mbps ≈ 1.2 h
  (plus per-file overhead; plan 4–10 h wall with retries).
- Free disk required: ≥ 55 GiB (+51.4 GiB data; E: drive headroom to be confirmed at approval).

## Post-acquisition validation (before any stage re-run)
1. Per-file: size == manifest `expected_size`; FITS opens; header WAVELNTH/DATE-OBS/EXPTIME
   sane (sampled full-corpus header scan is cheap with memmap).
2. Counts per channel/date vs manifest; the 513 originally-missing rows attempted once
   (JSOC tree is static — most will remain gaps, recorded as such).
3. Rebuild caches with the original preprocessing (block means to 64²/128², log1p,
   per `vssc_sw/v2/aia.py` consumers), into **separate** output paths — never overwrite
   the daily cache.
4. Re-run stages 35–43 writing to a **separate result location** (new exp dirs via
   decision), compare cell-by-cell vs committed artefacts at `--tolerance 1e-12` /
   DEC-045 ensemble tolerance, and publish the diff table. Committed stage 35–43
   artefacts stay untouched until that comparison is reviewed.

## Checksum note
The AIA manifests record byte sizes, not SHA-256 (unlike the coronagraph manifest).
Integrity evidence is therefore size + FITS-header + decode checks; generating
SHA-256 for the recovered corpus at acquisition time is recommended (cheap: 51 GiB read).
