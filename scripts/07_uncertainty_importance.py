"""Stage 07: conformal uncertainty + feature importance (permutation + SHAP)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vssc_sw.models.uncertainty import conformal_all
from vssc_sw.evaluation.importance import run_importance


def main():
    print("=" * 60, flush=True)
    print("STAGE 07 — uncertainty + importance", flush=True)
    print("=" * 60, flush=True)
    conformal_all()
    run_importance()
    print("STAGE 07 OK")


if __name__ == "__main__":
    main()
