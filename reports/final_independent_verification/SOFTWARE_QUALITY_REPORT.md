# Software Quality Report

**Audit date:** 2026-12-13  
**Repository HEAD:** `13c1d1f` (`13c1d1f9f97fbdfb75ebafcd8c3f190660e4750a`)  
**Auditor role:** independent verification (read-only; no code/data/results/git changes, no training, no downloads)

## Software quality (independent re-run)

| Check | Expected | Observed | Status |
|---|---|---|---|
| Unit/integration tests | 322 passed, 0 failed (prompt: 317 — outdated) | 322 passed in 130.8s (this audit, independent run) | PASS |
| Lint (ruff check .) | clean | All checks passed | PASS |
| Types (mypy src) | clean | Success: no issues in 49 source files | PASS |
| Syntax (ast.parse all scripts+src) | no failures | 0 failures / 131 files | PASS |
| Empty modules | none unexpected | 1 empty file: src/vssc_sw/utils/__init__.py (package marker, benign) | PASS |
| Duplicate scripts | none | 82 scripts, 0 duplicate basenames | PASS |
| Hardcoded paths | none in code | 0 matches (config-driven paths via vssc_sw.config) | PASS |
| Dependencies pinned | lockfile present | requirements.lock.txt (790 B) + pyproject.toml present | PASS |
| Completion gate (stage 30) | 22/22 PASS | re-verified via cascade re-run 2026-12-13 (completion.json verdict PASS, 5 documented gaps) | PASS |
| Claim ledger | 145 claims trace to artefacts | stage 27 exit 0 in cascade re-run; ledger unchanged by stage 64 (probe claims in DEC-116/exp_52) | PASS |

Warnings: 41 pytest warnings (deprecation warnings from numpy/pandas upstream, no failures).
GPU dependence is optional-path only (tree models CPU/GPU-agnostic via tree_device;
XGBoost booster pinned to CPU for serialisation, models.py) — inference benchmark
(RTX 3050) recorded in finalization reports; no expensive benchmarks re-run in this audit.
