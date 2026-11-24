"""Stage 16 — CME parameter regression (speed, width, position angle)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2.cme_tasks import build_cme_parameter_table, run_parameter_regression  # noqa: E402


def main():
    P = paths()
    exp = P["results"] / "exp_05_cme_parameters"
    exp.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print("STAGE 16 — CME parameter regression", flush=True)
    print("=" * 70, flush=True)

    table, cols = build_cme_parameter_table(P)
    print(f"[table] events={len(table)} features={len(cols)}", flush=True)
    table.to_parquet(P["processed"] / "v2" / "cme_parameter_table.parquet", index=False)

    res = run_parameter_regression(table, cols, exp)
    with open(exp / "cme_parameters.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=float)
    print(json.dumps(res["n"], indent=2), flush=True)
    print("STAGE 16 OK", flush=True)


if __name__ == "__main__":
    main()
