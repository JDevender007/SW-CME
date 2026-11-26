# `config/` — how the code finds files

This folder contains **one** file: `paths.yaml`, the single source of truth for every
filesystem location used by the code. It is read by `src/vssc_sw/config.py::paths()`,
which resolves each relative path against the project root and creates the output folders.

Do not hardcode a path anywhere else, and never write a drive letter into code or into an
artefact. If a new directory is needed, add a key here and read it through `paths()`.

Note the difference from the sibling folder:

| Folder | Holds | Read by |
|---|---|---|
| `config/` | filesystem locations (`paths.yaml`) | `vssc_sw/config.py` |
| `configs/` | the scientific contract (`splits.yaml`: dates, embargo, horizons, feature exclusions, CME label set) | `vssc_sw/v2/dataset.py`, `vssc_sw/v2/arrival.py` |

The two names are easy to confuse, so each folder carries this note.
