"""Single reproduce command for the ISW-CME v2 pipeline.

    python scripts/run_all_v2.py            # full run
    python scripts/run_all_v2.py --from 14  # resume at stage 14

Each stage is a separate process so a failure leaves the earlier artefacts intact.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = [
    (12, "12_build_dataset_v2.py"),
    (13, "13_baselines_v2.py"),
    (14, "14_train_trees_v2.py"),
    (15, "15_cme_occurrence.py"),
    (16, "16_cme_parameters.py"),
    (17, "17_uncertainty_v2.py"),
    (18, "18_aia_gate.py"),
    (19, "19_geomag_ablation.py"),
    (20, "20_figures_v2.py"),
    (21, "21_reports_v2.py"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=12)
    ap.add_argument("--only", type=int, nargs="*", default=None)
    args = ap.parse_args()

    log_dir = ROOT / "results" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in STAGES if s[0] >= args.start
            and (args.only is None or s[0] in args.only)]
    if not todo:
        print("nothing to do")
        return 0
    for num, script in todo:
        t0 = time.time()
        log = log_dir / f"stage{num}.log"
        print(f"[run_all] stage {num} -> {log.name}", flush=True)
        with open(log, "w", encoding="utf-8") as f:
            proc = subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / script)],
                                  stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        print(f"[run_all] stage {num} exit={proc.returncode} in {time.time() - t0:.1f}s",
              flush=True)
        if proc.returncode != 0:
            print(f"[run_all] FAILED at stage {num}; see {log}", flush=True)
            return proc.returncode
    print("[run_all] all stages OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
