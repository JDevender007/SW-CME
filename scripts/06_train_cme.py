"""Stage 06: CME arrival-time module."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vssc_sw.models.cme_arrival import train_cme


def main():
    print("=" * 60, flush=True)
    print("STAGE 06 — CME arrival-time prediction", flush=True)
    print("=" * 60, flush=True)
    out = train_cme()
    print(f"[cme] scope events: {out['n_events_scope']}, splits: {out['split_counts']}")
    print("STAGE 06 OK")


if __name__ == "__main__":
    main()
