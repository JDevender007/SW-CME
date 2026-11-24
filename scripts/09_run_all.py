"""Stage 09: orchestrate all stages with status logging."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = [
    ("01_prepare_omni", "OMNI split validation + MAJ-3 fix"),
    ("02_train_omni", "Dataset A trees + persistence + ensemble (CRIT-1 fix)"),
    ("02b_train_deep", "GRU/TCN per-horizon retraining"),
    ("04_extract_aia", "Full-scale AIA feature extraction"),
    ("05_train_abc", "Datasets B/C + delay ablation + common test"),
    ("06_train_cme", "CME arrival-time module"),
    ("07_uncertainty_importance", "Conformal UQ + importance"),
    ("03_verify_omni", "Independent verification harness"),
    ("08_figures", "All figures PNG+PDF"),
]


def main(only: list[str] | None = None):
    status = {}
    t_all = time.time()
    for stage, desc in STAGES:
        if only and stage not in only:
            continue
        script = ROOT / "scripts" / f"{stage}.py"
        print("\n" + "=" * 70, flush=True)
        print(f">>> {stage}: {desc}", flush=True)
        print("=" * 70, flush=True)
        t0 = time.time()
        proc = subprocess.run([sys.executable, str(script)], cwd=str(ROOT))
        status[stage] = {"returncode": proc.returncode, "seconds": round(time.time() - t0, 1),
                         "ok": proc.returncode == 0}
        if proc.returncode != 0:
            print(f"!!! stage {stage} FAILED (rc={proc.returncode})")
            break
    status["total_seconds"] = round(time.time() - t_all, 1)
    status["all_ok"] = all(s.get("ok") for s in status.values() if isinstance(s, dict))
    out = ROOT / "results" / "logs" / "run_all_summary.json"
    with open(out, "w") as f:
        json.dump(status, f, indent=2)
    print(json.dumps(status, indent=2))
    print("RUN_ALL", "OK" if status["all_ok"] else "INCOMPLETE")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(only=args if args else None)
