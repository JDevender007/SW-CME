# Morning Status — 2026-12-07

_Scheduled 07:00 (Asia/Kolkata) status report, produced read-and-summarise: no new
experiment was started by this report. Every number is read from an artefact at the
stated time; none is typed from memory. Evidence labels: `[VERIFIED-CODE]`,
`[VERIFIED-DATA]`, `[VERIFIED-RESULT]`, `[LITERATURE]`, `[INFERRED]`, `[ASSUMED]`,
`[NOT-AVAILABLE]`._

## 1. Overnight repro run — outcome and both verdicts

The overnight waiter (shell `sh_24ae56d34001k0w3WQ9SQK6XDL`) was cancelled by a server
restart, but its output file had already captured the run's exit. The run in clone
`isw_repro_736f0e1` completed **23 of 32 stages** — stages 12…37 including `18b`, every
one `exit=0` (`18b` in 131.9 s; 35/36/37 in 1795.6/3209.1/2823.2 s) — and was killed
while stage 38 was running. `[VERIFIED-DATA]` (`results/logs/full_repro.log`)

Both comparisons were re-run manually this morning (the waiter died before the
tolerance run finished):

| comparison | verdict | cells | exit |
|---|---|---|---|
| exact (DEC-044 default) | **DRIFT** | 279 (277 changed + 2 rows) | 1 |
| `--tolerance 1e-12` (DEC-045) | **DRIFT** | 14 (12 changed + 2 rows) across 7 files | 1 |

`[VERIFIED-RESULT]` (`scripts/compare_results.py` stdout, run 2026-12-07)

**Attribution of the 14 residual cells** — every one structural, none a scientific
value moved:

| cells | field | cause | label |
|---|---|---|---|
| 6 | `data/manifests/model_manifest.json` (`n_files` 965→544, `total_bytes`, `total_gb`, `n_predictions` 801→380, `files` list rows) + `model_manifest.csv` (`<rows>` 965→544) | stage 26 ran **mid-sequence** in the clone (mtime 2026-12-06 17:58:36) when the 421 prediction files of later stages did not exist yet; `n_models` is 164 on both sides. The committed reference came from a **post-hoc** full scan instead | `[VERIFIED-DATA]` `[INFERRED]` |
| 4 | `compute.total_train_seconds` in `exp_21`…`exp_24` (e.g. 1084.9→1282.9) | wall-clock; `IGNORED_KEYS` lists `train_seconds` but `is_ignored()` matches the whole last path segment, so `total_train_seconds` is counted as a scientific cell | `[VERIFIED-CODE]` |
| 4 | `seed_robustness.csv` `mae_by_seed` ×2, `skill_by_seed` ×2 | cells hold dict reprs, so `_cell()` types them as **text** and `--tolerance` cannot apply; observed diffs are ULP-scale (e.g. 46.77328026076726 → …67265, ≈1e-16 relative) | `[VERIFIED-CODE]` `[VERIFIED-RESULT]` |

The exact run's other **265 changed cells** (277 − 12) are last-digit float differences
across train/test metrics (e.g. MAE 0.3981662896794431 → …432): the multi-thread
ensemble non-determinism DEC-045 measured at ≤2.8e-13, invisible at 1e-12.
`[VERIFIED-RESULT]` (DEC-045 row)

Further manifest evidence (diagnostic over `git show HEAD:` vs the clone's copy):
the 544 overlapping files are **164 models, all byte-identical** (training is
deterministic) plus 380 predictions, of which **80 sha-differ** (all `prediction`
kind, byte-level float noise consistent with the ULP story) and **all 544 have
different mtimes** (clone regenerated 2026-12-06 vs reference 2026-12-03).
`[VERIFIED-DATA]`

**Consequence for the final verdict:** re-running stage 26 in the clone would swap the
6 coverage cells for ~965 `modified_utc` text cells (filesystem metadata can never
reproduce across checkouts), so the honest completion is to leave stage 26 as run and
attribute the cells as above. **No clean REPRODUCES/DRIFT verdict exists yet** — the
resume (section 2) must finish first. `[NOT-AVAILABLE]`

## 2. The two runs started today (user instruction, "start 2 runs also")

1. **Repro resume** — `python scripts/run_all_v2.py --from 38` (shell
   `sh_24eea1822001JsdXp3fQ817lI2`): stage 38 re-ran from scratch and finished
   `exit=0 in 1778.3 s`, writing `exp_25_aia_association/aia_association.json` and
   `reports/AIA_IMAGE_ASSOCIATION.md`; **stage 39 running as of 11:29:05**.
   Remaining after 39: 40, 41, 42, 20, 21, 27, 30. ETA ≈3–4 h `[INFERRED]` from
   stages 35–38 at 30–53 min each.
2. **Download retry** — `python scripts/download_aia_channels.py` (shell
   `sh_24eea182100125njCXsucSbewj`): **stopped on user instruction** (kill → exit 1)
   after its last progress line `1500/6450 ok=1273 missing=227 failed=0`.

Download delta from two timestamped manifest reads `[VERIFIED-DATA]`
(`download_manifest_channels.csv`):

| time | rows | verified | missing | failed |
|---|---|---|---|---|
| 10:44:04 | 22,515 | 22,271 | 227 | 17 |
| 10:50:06 (stopped) | 23,610 | 23,383 | 227 | 0 |

Δ +1,095 rows, +1,112 verified, −17 failed; `missing` unchanged at 227 (archive-side:
files the server does not serve). The run also recovered 244 on-disk files that were
absent from the manifest. On disk now: **23,421 / 28,560 FITS (82 %)** across the five
trees — `SWP_94` 4,681 · `SWP_131` 4,682 · `SWP_171` 4,686 · `SWP_304` 4,685 ·
`SWP_335` 4,687 (read 10:50). E: free 81.5 GB.

## 3. Scope decision — training locked to 193/211 (DEC-065)

User instruction 2026-12-07 → **DEC-065** appended to `docs/DECISION_LOG.md`:
training uses only the 193 and 211 A channels; the other five wavelengths sit unused
on disk; a wavelength enters training only **after a measurement shows it raises
accuracy** (then: finish the download and retrain). The instruction changed no code —
training already used exactly these two channels: `vssc_sw.data.aia._discover()`
rglobs only the `aia_193`/`aia_211` config roots and no stage script references
`raw/SWP_94`…`raw/SWP_335`. `[VERIFIED-CODE]`

Regeneration chain for the new row, all green:

- column check on the appended row: **1 passed** `[VERIFIED-RESULT]`
- `scripts/21_reports_v2.py` → **STAGE 21 OK** (README range now DEC-065)
- `scripts/30_completion_report_v2.py` → **STAGE 30 OK**: 169 tests passed, ruff exit 0,
  mypy exit 0; 26 attestations, 22 checks (22 passed), 5 documented gaps
- `scripts/check_all.py` → **lint PASS 0.7 s · types PASS 5.3 s · 169 passed 108.5 s ·
  [CHECK_ALL OK]** `[VERIFIED-RESULT]`

## 4. Synthesis report refreshed (stale-state fix)

Three present-tense phrases in `scripts/make_synthesis_report.py` that the halt
falsified were corrected and the report regenerated: "acquisition … still running /
in progress" → halted 2026-12-07 per DEC-065; "other five channels `[NOT-AVAILABLE]`
on disk" → unused-channel framing with live manifest counts; open item (1) reworded
around the DEC-065 accuracy gate. Diff in `reports/SYNTHESIS_REPORT.md` = 5 lines
(timestamp; decisions 64→65 in two places; imagery block; open items); generator is
ruff-clean; its derived print: `claims=131 decisions=65 stages=32 figures=20`.
`[VERIFIED-RESULT]`

## 5. Repository state (prepared, **not committed** — left for review)

HEAD `910fa96` == `origin/main`, CI green from the previous push. Dirty set from
today's work: `docs/DECISION_LOG.md`, `README.md`,
`reports/PROJECT_COMPLETION_REPORT.md`, `reports/SYNTHESIS_REPORT.md`,
`scripts/make_synthesis_report.py`,
`results/exp_17_completion/{completion.json,pytest_output.txt,static_gates.json,static_gates.txt}`,
plus this report (untracked). No frozen evidence touched (`archive/`,
`reports/project_audit/` clean in `git status`). `[VERIFIED-DATA]`

## 6. Corpus and disk (all reads 2026-12-07)

- **Training corpus (the only channels used):** daily `SWP_193` 5,662 · `SWP_211`
  5,638 FITS; 6-hourly `SWP_193_6h` 22,637 · `SWP_211_6h` 22,626 (kept — stage 35
  consumes them and DEC-044 regenerability depends on them). `[VERIFIED-DATA]`
- **Partial, unused:** `SWP_94/131/171/304/335` = 23,421 FITS (82 %) — retained,
  never deleted, read by no stage. `[VERIFIED-DATA]` `[VERIFIED-CODE]`
- All trees under `data/raw/SDO_AIA_Daily_Dataset/raw/`: **79,984 FITS** total
  (channel trees are `SWP_<int(channel)>` — `local_path()` strips leading zeros,
  line 91). E: free 81.5 GB.

## 7. Open items

1. **Wavelength probe** (the DEC-065 gate): deciding whether a non-193/211 channel
   raises accuracy needs a pre-registered A/B (extra-channel arm vs the 193/211
   anchor, model selection on validation MAE only). 82 % of every channel is already
   on disk, so the probe needs no further download. Not run, not pre-registered —
   awaiting the user's go. `[NOT-AVAILABLE]`
2. **Repro completion:** when stages 39–42, 20, 21, 27, 30 finish, run both
   comparisons for the final verdict; expected outcome is DRIFT with the 6+4+4
   structural cells attributed exactly as section 1 (the 265 ULP cells clear at
   1e-12).
3. **`model_manifest.json` treatment for DEC-044:** its `modified_utc` cells are
   filesystem metadata that cannot reproduce across checkouts, and stage 26's
   mid-sequence position disagrees with how the committed copy was produced.
   Options (add `modified_utc` to `IGNORED_KEYS`, exclude the provenance manifest
   from the comparison, or document the known structural drift) need a decision.
   `[NOT-AVAILABLE]` (no decision yet)
4. **Commit decision** for section 5's dirty set.
5. **Download remainder** 5,139 files ≈ 5.8 GB `[INFERRED]` (32.1 GB × 5,139/28,560)
   — one resumable command, only if item 1's probe wins.

_End of morning status. Repro run and gate outputs referenced above are in the
opencode shell store (`sh_24eea1822001JsdXp3fQ817lI2`, `sh_24f1db928001VDV3Xc42VogetM`)._
