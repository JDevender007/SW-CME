# Security

## Supported versions

| Version | Supported |
|---|---|
| 2.0.0 | Yes - the current pipeline, the only version fixed here |
| pre-v2 code (`omniweb/`, `archive/`) | No - frozen by `DEC-011`, never patched |

This is a research pipeline, not a service: no server, no login and no
web-facing surface; input is local data files and command-line flags. It does
make outbound requests (JSOC/SDO AIA archive, NASA DONKI API, OMNIWeb) and it
handles exactly one credential, the NASA API key.

## Secrets

* One credential exists in this project: `NASA_API_KEY` for the DONKI endpoint.
* It is read only from the process environment, then - on Windows - the per-user
  registry (`HKCU\Environment`), by `vssc_sw.config.nasa_api_key()`. Nothing
  else resolves a key: `config/paths.yaml` holds paths only.
* **No key may ever be written into this repository.** Not into a script, config,
  document, notebook, test fixture, manifest, log or the decision log. The
  manifest stores keyless URLs by construction (`scripts/download_donki.py` adds
  `api_key` at request time only) and every recorded HTTP body or exception
  string is scrubbed before it reaches a file, the log or stdout (`scrub()`,
  `DEC-039`).
* Manifests and logs are therefore keyless by design. If a key is ever pasted
  into a file or printed, treat it as compromised: rotate it at the issuer first,
  then remove it from the file and the history.
* `DEMO_KEY` is not a fallback: its documented quota (30 requests/hour,
  50/day) cannot cover the project window (`DEC-012`).

## What must stay out of version control

`data/raw/`, `data/processed/`, `/models/` (the trained-binary directory at the
repository root, which never matches the source package `src/vssc_sw/models/`),
`results/predictions/`, `results/figures/`, and the binary suffixes `*.parquet
*.joblib *.pkl *.h5 *.pt *.pth` are gitignored. Never force-add them, and never
add a credential file to any directory of this repository.

## Data licensing and provenance caveats

The MIT `LICENSE` covers the software in this repository only. It grants no
rights to the third-party datasets, which remain under their upstream terms;
check those terms before redistributing anything from `data/raw/`. None of the
datasets below is present in the git history (all are gitignored), and their
provenance is documented in `docs/DATA_SOURCES.md`.

* **NASA DONKI API** (`api.nasa.gov`, endpoint `CME` only): 98 JSON chunks,
  9,003 records under `data/raw/donki/CME/`, manifest
  `data/raw/donki/download_manifest_donki.csv`. Acquired 2026-11-29 with a
  registered key under `DEC-012`/`DEC-039`; the registered-key rate limit is
  2500/hour (response header) and 429 is answered with `Retry-After`. Role is
  cross-check of the CDAW catalogue only; the key is never stored here.
* **JSOC / SDO AIA synoptic archive** (`jsoc1.stanford.edu`): daily FITS
  2010-05-13 to 2025-12-31 (11,300 files) and 6-hourly FITS 2010-05-13 to
  2026-01-10 (45,263 verified, 51.4 GB, 513 archive gaps, 0 failed per
  manifest). On 2026-11-28 the archive kept answering HEAD/200 while withholding
  response bodies after roughly 11k requests and 13 GB, so downloads must stay
  polite (`--delay`, reduced `--workers`, `scripts/resume_aia_6h.py`). Files are
  verified by content-length and FITS magic before they count.
* **OMNI hourly** (NASA GSFC OMNIWeb): the cleaned parquet
  (`omni_2010_2026_clean.parquet`, 140,496 rows, 2010-01-01 to 2026-01-10) was
  prepared upstream; this repository documents the cleaning applied
  (duplicate headers removed, sort and duplicate-timestamp drop, sentinel scan
  with zero hits, extremes flagged not deleted) but does not re-derive the
  upstream series.
* **CDAW CME catalogue**: `data/raw/cme/cme_catalog.parquet` (42,342 rows,
  1996-01-11 to 2026-07-31) plus the Richardson-Cane ICME matches
  (`matched_events.parquet`, 623 rows), copied locally as a third-party
  catalogue. It supplies the occurrence and parameter labels; stage 31 measures
  its disagreement with DONKI and neither catalogue is declared ground truth.

## Reporting a vulnerability

There is no contact address published anywhere in this repository. Open a
**private security advisory on the repository hosting this project** instead of
a public issue. Include the affected file or stage, the exact steps to reproduce
and the impact; attach a minimal redacted excerpt rather than a full artefact,
and never include a real API key - use a placeholder value.
