---
name: Bug report
about: A stage, script or test behaves differently from what the documentation says
title: "[stage NN] "
labels: ""
---

## Stage or file

<!-- Stage label from the orchestrator (12..32) or the exact path. -->

## How to reproduce

```
python scripts/run_all_v2.py --only NN
```

## Expected and actual

<!-- What the docs (RUNBOOK, a docstring, a DEC row) say should happen, and what
     happened instead. Paste the error line, not the whole log. -->

## Evidence

- log: `results/logs/stageNN.log`
- artefact: `results/exp_XX/...`
- commit: `git log -1 --format=%h`

## Environment

- [ ] full corpus present (stages that read `data/` ran)
- [ ] fresh clone, no `data/` (tests skip instead of failing)
- Python: <!-- output of `python --version` -->
- torch installed: <!-- yes / no; only stage 32 needs it -->

## Secrets

Never paste an API key, token, password or a full user path. Write
`<redacted>` instead; if a key was exposed, rotate it at the issuer first and
see `SECURITY.md`.
