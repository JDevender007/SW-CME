# `configs/` — the scientific contract

`splits.yaml` is the split contract: the chronological boundaries, the per-horizon embargo
rule, the horizon list, the default feature exclusions (geomagnetic response indices) and
the CME label policy. Changing it changes what every reported number means, so it is a
governed file: a change needs a row in `docs/DECISION_LOG.md`.

It is *not* a path file. Filesystem locations live in the sibling `config/paths.yaml`,
which `vssc_sw/config.py` resolves into absolute paths.

| Folder | Holds | Read by |
|---|---|---|
| `config/` | filesystem locations (`paths.yaml`) | `vssc_sw/config.py` |
| `configs/` | dates, embargo, horizons, feature exclusions, label policy (`splits.yaml`) | `vssc_sw/v2/dataset.py`, `vssc_sw/v2/arrival.py` |

The two names are easy to confuse, so each folder carries this note.
