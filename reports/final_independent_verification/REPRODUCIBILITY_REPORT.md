# Reproducibility & Software Quality — evidence base

**Audit date:** 2026-12-13  
**Repository HEAD:** `13c1d1f` (`13c1d1f9f97fbdfb75ebafcd8c3f190660e4750a`)  
**Auditor role:** independent verification (read-only; no code/data/results/git changes, no training, no downloads)

## Independent checks executed this audit (read-only)

| Check | Expected | Observed | Status |
|---|---|---|---|
| pytest (full suite) | 322 passed (prompt dossier says 317 — outdated) | 322 passed, 0 failed, 41 warnings, 130.8s (independent re-run) | PASS |
| ruff | clean | All checks passed | PASS |
| mypy (src) | clean | Success: no issues in 49 source files | PASS |
| Whole-tree compare vs HEAD (tol 1e-12) | REPRODUCES | 661 tracked artefacts reproduce; sole diffs = 2 untracked operational status JSONs in results/logs (added, not tracked results) | PARTIAL |
| Tracked artefact count | 635 (prompt) | 661 tracked .json/.csv under results/ + data/manifests | PARTIAL |
| Syntax scan (scripts+src) | no failures | 0 syntax failures (ast.parse); 82 scripts, 49 src files; 1 empty file = src/vssc_sw/utils/__init__.py (benign) | PASS |
| Hardcoded absolute paths in code | none | 0 files match E:\\VSSC_Project / C:\\Users\\ patterns in scripts/src | PASS |
| Active duplicate jobs at audit start | none | no run_all/download/autopilot python processes found | PASS |
| Stages 35-42 fresh reproducibility | bit-exact vs committed | re-ran exit 0 on recovered corpus, but compare = DRIFT (frame set 22,501 vs 22,540; gaps 592 vs 513) -> committed restored per DEC-113 (DEC-115) | PARTIAL |
| Stage 43 reproducibility | regenerable | NOT regenerable today: DEC-064 7ch corpus absent from disk; committed exp_30 + Dec cold rerun stand | FAIL |
| Determinism controls | seeded, deterministic kernels | seed 42 factories; stage35/59 docs: cudnn deterministic verified bit-exact on re-run (Dec) | PASS |

Cold-run status at audit start: **no cold run active** (verified process list). No cold run
was launched (prompt rule). Per-stage reproducibility evidence: December cold rerun
(DEC-103, 38 stages exit 0) + December-13 recovery re-runs (35-42 exit 0, drift classified).
Stage runtimes (Dec-13 reruns): 35:2680s 36:4477s 37:3882s 38:~1870s 39:1898s 40:~2920s
41:3913s 42:~2000s; stage 64: 4027s. Hardware evidence in repo:
`reports/finalization/` inference benchmark (RTX 3050, peak VRAM ≤211 MB for checkpoint
inference) — not re-benchmarked here per prompt rule 3.
