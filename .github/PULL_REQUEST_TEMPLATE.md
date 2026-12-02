## What and why

<!-- One paragraph: what changes, which stage or module, and why. If it changes
     a protocol, give the DEC row. If it fixes a defect, give the COR row. -->

## Evidence

<!-- For every number this change adds or alters. A number without a ledger row
     must not be merged. Add rows, do not restate numbers here. -->

| Claim | Artefact (path) | Ledger row |
|---|---|---|
| | | |

## Checklist

- [ ] `python scripts/check_all.py` passes: lint, types and 66 tests
- [ ] No new lint finding and no new type error (the gate is the check, not an eyeball)
- [ ] Every new or changed number has a `docs/CLAIM_LEDGER.md` row, and
      `python scripts/27_verify_claims.py` reports 0 drift
- [ ] A protocol change (splits, labels, seeds, architectures, tolerances,
      claim rules) has a DEC row in `docs/DECISION_LOG.md` written **before**
      the code it governs
- [ ] The test split was not used for selection, and nothing was tuned on test
- [ ] Splits, seeds and embargo rules in `configs/splits.yaml` are untouched
- [ ] No hardcoded drive path; artefacts store project-relative paths
- [ ] No secret in any file, log, manifest or diff (the NASA key lives in the
      environment only)
- [ ] New figures are 300-DPI PNG + PDF + source CSV and are registered in
      `results/exp_09_figures/figure_index.json`
- [ ] Nothing deleted: invalid output is quarantined; `data/raw/`, `models/`
      and the frozen evidence (`archive/`, `reports/project_audit/`) untouched
- [ ] Files that stage 21 or stage 30 regenerates were not hand-edited
      (see `CONTRIBUTING.md` section 9)
