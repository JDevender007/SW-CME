"""Finish orchestrator: run everything remaining with zero interaction.

Chain: wait for Track A (``run_all_v2.py --only 37 39 41 43``) to exit, verify
each of its stage exits from its log (retrying any missing/failed stage once),
run stages 38/40/42 sequentially (one retry each), then launch
``autopilot_aia_recovery.py --from-stage 44`` for the DEC-113 compare,
daily-vs-6h reports, stage 64, DEC-115/116, cascade 20/21/27/30, pytest and
the gated commit/push. Any stage that still fails after its retry marks the
run BLOCKED in ``results/logs/autopilot_finish_status.json`` and stops before
the combine step. Progress mirrors to that status file after every step.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PYTHONUSERBASE", r"D:\Environment\Python_Environment\userbase")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

STATUS_PATH = ROOT / "results" / "logs" / "autopilot_finish_status.json"
TRACK_A_LOG = ROOT / "results" / "logs" / "trackA.out.log"
TRACK_A_ARGS = "run_all_v2.py --only 37 39 41 43"
TRACK_A_STAGES = [37, 39, 41, 43]
QUEUED_STAGES = [38, 40, 42]
# stage 43 needs the DEC-064 seven-channel daily corpus, absent from disk
# (only download_manifest_channels.csv survives); exp_30 stays committed
SKIPPED_STAGES = {43: "DEC-064 seven-channel corpus absent from disk; exp_30 carried over committed"}

STATUS: dict = {"state": "starting", "started_at": datetime.now().isoformat(),
                "stages": {}}


def log(msg: str) -> None:
    print(f"[finish {datetime.now():%H:%M:%S}] {msg}", flush=True)


def save() -> None:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(json.dumps(STATUS, indent=2), encoding="utf-8")


def find_pids(substr: str) -> list[int]:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
         f"Where-Object {{ $_.CommandLine -match '{re.escape(substr)}' }} | "
         "Select-Object -ExpandProperty ProcessId"],
        capture_output=True, text=True).stdout
    return [int(x) for x in out.split() if x.strip().isdigit()]


def parse_exits(log_path: Path) -> dict[int, int]:
    if not log_path.exists():
        return {}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return {int(m.group(1)): int(m.group(2))
            for m in re.finditer(r"\[run_all\] stage (\d+) exit=(\d+)", text)}


def run_stage(n: int) -> int:
    log(f"running stage {n}")
    proc = subprocess.run([sys.executable, "-u", "scripts/run_all_v2.py",
                           "--only", str(n)], cwd=ROOT)
    STATUS["stages"][str(n)] = proc.returncode
    save()
    log(f"stage {n} exit={proc.returncode}")
    return proc.returncode


def main() -> int:
    save()
    # 0. refuse ambiguous states: only Track A may be running
    others = [p for p in find_pids("run_all_v2") if p not in find_pids(TRACK_A_ARGS)]
    if others:
        STATUS["state"] = "blocked_ambiguous_processes"
        STATUS["pids"] = others
        save()
        log(f"BLOCKED: unexpected run_all processes {others}; refusing to start")
        return 1

    # 1. wait for Track A to finish its sequence
    STATUS["state"] = "waiting_track_a"
    save()
    while find_pids(TRACK_A_ARGS):
        log("Track A still running; recheck in 120s")
        time.sleep(120)
    exits = parse_exits(TRACK_A_LOG)
    STATUS["track_a_exits"] = {str(k): v for k, v in exits.items()}
    STATUS["stages"].update({str(k): v for k, v in exits.items()
                             if k in TRACK_A_STAGES})
    save()
    log(f"Track A finished; exits={exits}")

    # 2. retry any Track A stage that failed or never ran (skipped stages logged)
    for n in TRACK_A_STAGES:
        if n in SKIPPED_STAGES:
            STATUS["stages"][str(n)] = "skipped"
            STATUS.setdefault("skipped_stages", {})[str(n)] = SKIPPED_STAGES[n]
            save()
            log(f"stage {n} SKIPPED: {SKIPPED_STAGES[n]}")
            continue
        if exits.get(n) != 0:
            log(f"stage {n} missing/failed in Track A (exit={exits.get(n)}); retrying solo")
            if run_stage(n) != 0 and run_stage(n) != 0:
                STATUS["state"] = "blocked_stage_failure"
                STATUS["failed_stage"] = n
                save()
                log(f"BLOCKED: stage {n} failed twice; combine not started")
                return 1

    # 3. queued stages 38/40/42 sequentially
    STATUS["state"] = "running_queued_stages"
    save()
    for n in QUEUED_STAGES:
        if run_stage(n) != 0 and run_stage(n) != 0:
            STATUS["state"] = "blocked_stage_failure"
            STATUS["failed_stage"] = n
            save()
            log(f"BLOCKED: stage {n} failed twice; combine not started")
            return 1

    # 4. combine: compare, reports, stage 64, decisions, cascade, gates, commit
    STATUS["state"] = "combining"
    save()
    log("launching autopilot combine (--from-stage 44)")
    proc = subprocess.run([sys.executable, "-u",
                           "scripts/autopilot_aia_recovery.py",
                           "--from-stage", "44"], cwd=ROOT)
    STATUS["combine_exit"] = proc.returncode
    STATUS["state"] = "done" if proc.returncode == 0 else "combine_failed"
    STATUS["finished_at"] = datetime.now().isoformat()
    save()
    log(f"FINISH state={STATUS['state']} combine_exit={proc.returncode}")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
