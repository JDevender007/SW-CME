"""Stage 26 — hash manifest for every trained model and released prediction table.

The dataset is hashed by stage 12 (`data/manifests/manifest_core.json`), but the ~18 GB
of trained artefacts under `models/v2/` and the released predictions under
`results/predictions/` had no manifest. Because binaries are excluded from version
control, nothing could verify their provenance. This stage writes
`data/manifests/model_manifest.json` and a flat CSV with sha256, size and mtime for every
artefact, so any result can be tied to the exact file that produced it.

It reads only; nothing is moved, rewritten or deleted.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402

SUFFIXES = {".joblib", ".parquet", ".pkl", ".h5", ".json", ".csv"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    P = paths()
    print("=" * 70, flush=True)
    print("STAGE 26 — artefact hash manifest", flush=True)
    print("=" * 70, flush=True)

    roots = [P["models"] / "v2", P["predictions"]]
    rows = []
    for root in roots:
        if not root.exists():
            continue
        for f in sorted(root.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in SUFFIXES:
                continue
            st = f.stat()
            rows.append({
                "path": f.relative_to(P["project_root"]).as_posix(),
                "sha256": sha256(f),
                "bytes": int(st.st_size),
                "modified_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)
                                       .isoformat(timespec="seconds"),
                "kind": "model" if f.suffix == ".joblib" else "prediction",
            })

    tab = pd.DataFrame(rows)
    out_dir = P["project_root"] / "data" / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out_dir / "model_manifest.csv", index=False)

    total = int(tab["bytes"].sum()) if len(tab) else 0
    summary = {
        "n_files": int(len(tab)),
        "total_bytes": total,
        "total_gb": round(total / 1e9, 3),
        "n_models": int((tab["kind"] == "model").sum()),
        "n_predictions": int((tab["kind"] == "prediction").sum()),
        "roots": [r.relative_to(P["project_root"]).as_posix() for r in roots],
        "note": "sha256 of every model and prediction artefact; regenerate with "
                "python scripts/26_artefact_manifest.py",
        "files": tab.to_dict(orient="records"),
    }
    with open(out_dir / "model_manifest.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[manifest] {summary['n_files']:,} files, {summary['total_gb']:.2f} GB, "
          f"{summary['n_models']:,} models, {summary['n_predictions']:,} predictions",
          flush=True)
    print("STAGE 26 OK", flush=True)


if __name__ == "__main__":
    main()
