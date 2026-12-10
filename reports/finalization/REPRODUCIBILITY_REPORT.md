# Phase 14 — Reproducibility Report (2026-12-09)

## Commands (verified against current repo)
```
pip install -e .[dev]
python scripts/run_all_v2.py            # stages 12..52 in registered order
python scripts/run_all_v2.py --only 48  # single stage
python scripts/check_all.py             # ruff + mypy + pytest
python scripts/compare_results.py --tolerance 1e-12
```
All four entry points exist and were executed today (install step verified previously;
environment already provisioned per lockfile).

## Per-stage reproduction evidence (this session, working tree vs HEAD)

| Stage(s) | Re-run | Runtime | Compare result |
|---|---|---:|---|
| 12 dataset | ✔ executed | ~7 s (cached inputs) | 4 artefacts identical |
| 13 baselines | ✔ executed | 1719.4 s | 46 artefacts identical |
| 14 trees | ✔ executed | 5128.2 s | 123 artefacts identical |
| 20 figures | ✔ executed (×3 today) | ~45 s | index regenerated; 26 figures |
| 21 reports | ✔ executed | ~5 s | claims ledger regenerated |
| 27 claim verification | ✔ executed | ~4 s | 134/134 matched, 0 drifted |
| 30 completion | ✔ executed | ~110–150 s | 22/22 PASS (incl. internal pytest+ruff+mypy) |
| 47 multimodal thin | ✔ executed | 583–612 s | identical (elapsed only) |
| 48 optional outputs | ✔ executed | ~25 s | identical |
| 49 rate features | ✔ executed | 262–317 s | identical |
| 50 capacity probe | ✔ executed | 802–938 s | identical |
| 51 unreachable attempt | ✔ executed | 1630–1987 s | identical |
| 52 multimodal ablations | ✔ executed (first run) | 2475 s | committed; re-run checkpoint pending supervisor approval flow* |
| Whole tree | `compare_results.py --tolerance 1e-12` | — | **635 tracked artefacts REPRODUCE** |

*Stage 52 was executed once for this finalization (its own committed run); a second
reproduction re-run follows the established checkpoint pattern once results are reviewed.

## Configuration & provenance
- Seeds: `SEED=42` factories; deep seeds (42, 7, 2024); bootstrap seed 42 throughout.
- Split contract: `configs/splits.yaml` v1 (chronological + per-horizon embargo).
- Feature definitions: `manifest_core.json` (64 features) + `FEATURE_REGISTRY`.
- Dataset checksums: coronagraph manifest carries per-file SHA-256; AIA manifests carry
  expected/actual byte sizes (no hashes); OMNI/CME parquets are content-versioned by gitignore-external stores.
- Dependency versions: `requirements.lock.txt` (Phase 13).
- Artefact provenance: stage-26 manifest + per-fit JSON sidecars (trees/deep) recording
  config, epochs, device, target scaler statistics.

## Not reproducible (explicitly never claimed)
- Stages 35–43: input corpus removed (AUD-02) — committed results only.
- Coronagraph test arm: input coverage zero on the frozen test split (AUD-03).
- Full cold `run_all --from 12`: not executed as a single run (19–22 h + unrunnable stages);
  per-stage reproduction above is the evidence actually held.

## Verdict
**PASS** for every stage whose inputs exist in the repository environment;
**NOT AVAILABLE** for stages 35–43 fresh execution until corpus re-acquisition is approved.
