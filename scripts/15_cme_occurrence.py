"""Stage 15 — CME occurrence classification (windows 6/12/24 h)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2.cme_tasks import occurrence_table_markdown, run_occurrence  # noqa: E402
from vssc_sw.v2.dataset import build_all  # noqa: E402


def main():
    P = paths()
    exp = P["results"] / "exp_04_cme_occurrence"
    exp.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print("STAGE 15 — CME occurrence classification", flush=True)
    print("=" * 70, flush=True)

    ds = build_all(horizons=[1, 24], save=False, verbose=False)
    cat = P["cme_dir"] / "cme_catalog.parquet"
    occ = {kind: run_occurrence(ds, cat, exp, windows=(6, 12, 24), label_kind=kind)
           for kind in ("halo", "any")}

    with open(exp / "occurrence.json", "w", encoding="utf-8") as f:
        json.dump(occ, f, indent=2, default=float)
    md = occurrence_table_markdown(occ)
    (exp / "occurrence_table.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    print("STAGE 15 OK", flush=True)


if __name__ == "__main__":
    main()
