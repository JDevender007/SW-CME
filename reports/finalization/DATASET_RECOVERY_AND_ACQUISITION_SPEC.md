# Phase 5 — Dataset Recovery Assessment & Acquisition Specification (2026-12-09)

Read-only assessment. **No data was downloaded.** Approval-gated items are marked
`APPROVAL REQUIRED` with storage/time estimates per master-prompt §20.

## A. AIA 6-hourly corpus (stages 35–43 inputs)

### Search result: original corpus NOT FOUND locally
- Searched `data/` and `results/` trees for 6-hourly FITS directories/caches
  (`*6h*` — only occurrence-window prediction parquets match; no image corpus).
- `data/raw/` contains only `cme/`, `coronagraph/`, `donki/`, `SDO_AIA_Daily_Dataset/`
  (daily corpus). No `SWP_193_6h/` or `SWP_211_6h/` directories survive.
- The daily corpus and all three download manifests **are intact**:

| Manifest | Rows | Verified | Missing/failed |
|---|---:|---:|---|
| `download_manifest_daily.csv` | 11,315 | 11,299 | 16 failed |
| `download_manifest_6h.csv` | 45,776 | **45,263** | 513 missing |
| `download_manifest_channels.csv` | 28,560 | 28,319 | 241 missing |

Manifests carry per-file `filename, channel, date, url, expected_size, actual_size,
status, error` — the exact acquisition specification already exists.
Downloader: `scripts/download_aia_6h.py` (DEC-037) — deterministic JSOC static-tree URLs
`https://jsoc1.stanford.edu/data/aia/synoptic/YYYY/MM/DD/H{HH00}/AIA{YYYYMMDD}_{HH00}_{CH}.fits`,
resumable via manifest status, `--preflight` mode available.
Cadence: H0000/H0600/H1200/H1800, channels 193/211 Å (synoptic, 4096×4096 FITS).
Preprocessing for stages 35–43: block-average to 64×64 (128×128 variant in stage 37),
log1p scaling, per `src/vssc_sw/v2/aia.py` (no aiapy degradation correction was applied;
daily cache provenance in `docs/DATA_PREPROCESSING.md`).

### Storage / time estimate (measured from held daily FITS)
- Sampled 600 daily FITS (193+211): median **1.17 MB**, mean 1.16 MB.
- 45,263 files ⇒ **≈53 GB** raw FITS.
- Download duration at sustained throughput: 10 Mbps ≈ 12 h · 50 Mbps ≈ 2.4 h ·
  100 Mbps ≈ 1.2 h (plus per-file overhead; expect 4–10 h wall at typical home/SD rolling rates).
- Post-acquisition: integrity re-validation vs manifest `expected_size` (hashes not recorded
  for AIA — size+header checks), cache rebuild, stages 35–43 re-run ≈10–12 h compute,
  then cell-by-cell comparison vs committed results (DEC-044 tolerance).

**`APPROVAL REQUIRED` — AIA 6-hourly re-acquisition:** ≈53 GB disk, 4–10 h download,
+14–16 h validation/compute. Benefit: stages 35–43 become freshly reproducible.
Risk: JSOC availability/rate limits; mitigated by resumable manifest downloader.

### Do committed stage 35–43 results correspond to this corpus?
Yes by construction: stage artefacts record the corpus row counts and the daily-arm
anchors reproduce stage 34 to ~1e-14 (e.g. stage 35 daily arm vs stage 34 fusion).
The committed numbers are internally consistent; only fresh re-execution is impossible
without the files.

## B. Coronagraph coverage

### Frozen test events (manifest written)
`reports/finalization/coronagraph_test_events_manifest.csv` — all 89 primary test
events (event_id, CDAW id, event time t, linear speed). First test event
2020-12-07 (`CDAW_20201207162406`); held frames end **2020-10-07**.

### Coverage verification (executed)
- Processed frames: 3,751, spanning 2010-01-01 00:06 → 2020-10-07 00:00 UTC (median gap 24 h).
- Test events with ≥1 frame within [t, t+72h]: **0/89** (independently recomputed).
- Train/val coverage exists (frames span 2010–2020-10); only the test period is uncovered.

### The 3,759 vs 3,751 difference — exact accounting
- Raw dir files: 3,758 JP2 + 1 manifest CSV = 3,759.
- Manifest (`download_manifest_coronagraph.csv`, 3,933 rows): 3,751 `verified` + 182 `gap`.
- Stage 46 consumed exactly the 3,751 manifest-verified frames; `frames_failed = 0`.
- The 7 extra JP2s on disk are **2020-10-08 … 2020-10-13 frames downloaded after the
  manifest freeze** (ids 125282754…125283375) — present but never manifested or processed.
  They do not affect coverage conclusions (all predate the first test event).

### Acquisition estimate for test coverage
- Required: LASCO C2 (sourceId 4, as existing pipeline) daily frames 2020-10-08 → 2026-01-10
  ≈ 1,920 frames ≈ 1,920 × ~69 KB (measured manifest `bytes`) ≈ **0.13 GB** — trivially small
  because Helioviewer JP2 browse images are ~70 KB (vs 1.17 MB FITS for AIA).
- At the existing ~1 frame/day sampling that is ≈ 1,920 requests; the existing downloader
  completed 3,933 manifest rows previously. Download time < 1 h expected.
- C3 (sourceId 5) would double volume (~0.26 GB) at the same cadence.

**`APPROVAL REQUIRED` — LASCO test-period acquisition:** ≈0.13 GB (C2) / 0.26 GB (C2+C3),
<1 h download, +~10 min feature extraction, then coverage re-evaluation; the coronagraph
arm may be evaluated on test only if coverage becomes defensible (pre-registered join rules
in DEC-072 already exist). Frozen split unchanged.

## C. STEREO

- Not held anywhere in the repository (no COR1/COR2 data, no manifests, no code paths).
- Scientific value if acquired: far-side/stereoscopic CME direction and speed deprojection
  (breaks LASCO plane-of-sky ambiguity) — directly relevant to Earth-directed labelling
  uncertainty (Task C / halo proxy weakness).
- Acquisition: STEREO COR1/COR2 level-0/1 FITS via SDAC/JSOC — event-window subsets for the
  326 primary events would be ~5–20 GB depending on cadence/resolution; full-mission is
  out of scope.
- **Assessment:** NOT necessary for the completed research questions (all committed results
  stand without it); useful only for a future deprojection study.

**`APPROVAL REQUIRED` — STEREO event-window acquisition:** est. 5–20 GB, hours of download,
new preprocessing pipeline required. Recommendation: defer unless supervisor commissions a
stereoscopic follow-up.

## Gate summary
| Item | Storage | Time | Decision needed |
|---|---|---|---|
| AIA 6h re-acquisition | ≈53 GB | 4–10 h download + 14–16 h validate/recompute | Approve / decline |
| LASCO C2 (+C3) test-period frames | 0.13–0.26 GB | <1 h + ~10 min processing | Approve / decline |
| STEREO event windows | 5–20 GB | hours + new pipeline | Approve / decline (defer recommended) |

Until approval: stages 35–43 remain committed-only — no claim of fresh
reproducibility is made, and the coronagraph arm remains NOT ESTIMABLE.
