"""Run every quality gate in one command: lint, types, tests.

    python scripts/check_all.py                # all gates
    python scripts/check_all.py --only lint    # one or more: lint,types,tests
    python scripts/check_all.py --list         # show the gates and their commands

Each gate runs to completion even if an earlier one fails, so a single run shows
every problem. Exit code is 0 only when all selected gates pass. The commands
are the same ones CI runs (.github/workflows/ci.yml), so a green local run means
a green build; the only difference is the data: CI has no dataset, and the tests
that need one skip themselves.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: gate name -> (description, command). Commands run from the repo root.
GATES: dict[str, tuple[str, list[str]]] = {
    "lint": (
        "ruff check . -- frozen archive/ and reports/project_audit/ excluded",
        [sys.executable, "-m", "ruff", "check", "."],
    ),
    "types": (
        "mypy src/vssc_sw",
        [sys.executable, "-m", "mypy", "src/vssc_sw"],
    ),
    "tests": (
        "pytest tests -q",
        [sys.executable, "-m", "pytest", "tests", "-q"],
    ),
}


def run_gate(name: str) -> tuple[bool, float]:
    desc, cmd = GATES[name]
    print(f"\n[gate] {name}: {desc}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT)
    dt = time.perf_counter() - t0
    ok = proc.returncode == 0
    print(f"[gate] {name}: {'PASS' if ok else 'FAIL'} in {dt:.1f}s", flush=True)
    return ok, dt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", choices=sorted(GATES), metavar="GATE",
                    help="run only these gates: " + ", ".join(sorted(GATES)))
    ap.add_argument("--list", action="store_true", help="list gates and exit")
    args = ap.parse_args()

    if args.list:
        for name, (desc, cmd) in GATES.items():
            print(f"{name:6s} {desc}")
            print(f"       {' '.join(cmd[1:])}")
        return 0

    selected = args.only or list(GATES)
    results = {name: run_gate(name) for name in selected}

    print("\n[summary]")
    for name, (ok, dt) in results.items():
        print(f"  {name:6s} {'PASS' if ok else 'FAIL'}  {dt:6.1f}s")
    failed = [n for n, (ok, _) in results.items() if not ok]
    if failed:
        print(f"\n[CHECK_ALL FAILED] {', '.join(failed)}")
        return 1
    print("\n[CHECK_ALL OK]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
