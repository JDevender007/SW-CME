# STEREO Verification Report — Event-Window Acquisition (2026-12-11)

Scope: DEC-091 acquisition only (download + manifest integrity). Feature
extraction/evaluation is item 4, covered by DEC-093 — not claimed here.

## Acquisition outcome
| Instrument | SourceId | Verified | Gap | Total targets |
|---|---:|---:|---:|---:|
| stereo_a_cor1 | 28 | 788 | 97 | 885 |
| stereo_a_cor2 | 29 | 793 | 92 | 885 |
| stereo_b_cor1 | 30 | 254 | 36 | 290 |
| stereo_b_cor2 | 31 | 288 | 2 | 290 |
| **Total** | | **2,123** | **227** | **2,350** |

Targets: 177 primary events × offsets {0, +6, +12, +24, +48} h (A always; B only
before 2014-09-27). Acceptance: nearest frame within 3 h of target.

## Integrity verification (executed)
- Every verified file (2,123) exists at its manifest path with exact byte size and
  **SHA-256 match — 0 problems**.
- No duplicate `image_id` within any instrument (dedup rule held).
- Per-event coverage file: `reports/finalization/stereo_coverage_by_event.csv`.

## Coverage
- Events with ≥1 verified frame: **170/177 (96.0 %)**; fully covered events (all
  targets verified or dedup-shared): **130**.
- Frames per covered event: mean 12.5, median 10, range 2–20.
- Gaps are uniform across offsets (42–48 per offset) — no systematic offset bias.
- Gap causes (sampled): STEREO-B cadence/outages (nearest frame 6–7 h from target
  in 2010–2011 examples) and isolated STEREO-A outages (e.g. RC0357, Sep 2011:
  nearest frames 37–47 h away). These are archive realities, recorded per-target
  in the manifest — not download failures.

## Storage
Browse JP2 as returned by Helioviewer (mixed native scales 128²–2048² by
instrument/date — documented for the feature-design decision DEC-093).

## Verdict
Acquisition **PASS**: complete, hash-verified, resumable manifest; coverage is
sufficient to design a STEREO feature arm over the primary events. No scientific
claim is made from these frames yet (that is DEC-093's job).
