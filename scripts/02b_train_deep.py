"""Stage 02b: GRU + TCN deep models per horizon (CPU; per-horizon targets, y standardized)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vssc_sw.models.deep import train_deep


def main():
    print("=" * 60, flush=True)
    print("STAGE 02b — deep models (GRU, TCN) per horizon", flush=True)
    print("=" * 60, flush=True)
    train_deep("gru")
    train_deep("tcn")
    print("STAGE 02b OK")


if __name__ == "__main__":
    main()
