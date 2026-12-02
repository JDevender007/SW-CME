"""Verify that the working tree reproduces a git revision, numerically (DEC-044).

The repository claims that re-running a stage reproduces its committed results.
This is the check that turns the claim into evidence: it parses both sides and
compares every scientific number, ignoring only wall-clock metadata (see
``vssc_sw.v2.repro.IGNORED_KEYS``).

    python scripts/compare_results.py                      # tree vs HEAD
    python scripts/compare_results.py --against 31a17f3    # tree vs an older commit
    python scripts/compare_results.py --path results/exp_03_trees
    python scripts/compare_results.py --tolerance 1e-12     # ensemble stages (DEC-045)

Exit 0 means "every counted cell is identical"; 1 means there is drift and the
differing cells are printed; 2 means the comparison itself could not run.

Run it after re-running a stage in place, or in a fresh clone after linking the
corpus and models, which is how the stage-13 artefact defect in COR-11 was
found: identical metrics, but a stale artefact from an older revision.

The default tolerance is exact, which is the right test for the linear and
baseline stages. Multi-threaded ensemble stages sum floats in parallel and land
within about 1e-13 of each other (measured in DEC-045: 2.8e-13 worst case, no
value changed at 4 significant digits, no selection flipped), so those stages are
checked with `--tolerance 1e-12`. A tolerance is never the default: it has to be
asked for, and DEC-045 says why.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import NoReturn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.v2 import repro  # noqa: E402

DEFAULT_PATHS = ("results", "data/manifests")
SUFFIXES = (".json", ".csv")
MAX_PRINT = 20


def die(message: str) -> NoReturn:
    """Report a problem with the comparison itself and exit 2 (1 means drift)."""
    print(f"[compare] {message}", file=sys.stderr, flush=True)
    raise SystemExit(2)


def git_text(*args: str) -> str:
    """Run git and return stdout as text, failing loudly if the command fails."""
    proc = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        die(f"git {' '.join(args)} failed: {err}")
    return proc.stdout.decode("utf-8", "replace")


def tracked(rev: str, paths: tuple[str, ...]) -> list[str]:
    out = git_text("ls-tree", "-r", "--name-only", rev, "--", *paths)
    return [p for p in out.splitlines() if p.endswith(SUFFIXES)]


def untracked(paths: tuple[str, ...]) -> list[str]:
    out = git_text("ls-files", "--others", "--exclude-standard", "--", *paths)
    return [p for p in out.splitlines() if p.endswith(SUFFIXES)]


def compare_file(path: str, rev: str, tol: float) -> list[repro.Diff]:
    target = ROOT / path
    if not target.exists():
        return [repro.Diff("removed", path, f"present at {rev}", None)]
    old_text = git_text("show", f"{rev}:{path}")
    new_text = target.read_text(encoding="utf-8", errors="replace")
    if path.endswith(".json"):
        try:
            return repro.compare_json(json.loads(old_text), json.loads(new_text), tol)
        except json.JSONDecodeError as exc:
            die(f"{path} is not JSON: {exc}")
    return repro.compare_csv(old_text, new_text, tol)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--against", default="HEAD", help="git revision to compare to")
    ap.add_argument("--path", action="append", default=None,
                    help=f"subtree to compare (repeatable; default: {', '.join(DEFAULT_PATHS)})")
    ap.add_argument("--tolerance", type=float, default=0.0,
                    help="relative tolerance for numeric cells (default: 0, exact)")
    ap.add_argument("--max-print", type=int, default=MAX_PRINT,
                    help="how many differing cells to list")
    args = ap.parse_args()
    paths = tuple(args.path) if args.path else DEFAULT_PATHS

    print("=" * 70, flush=True)
    print(f"COMPARE RESULTS - working tree vs {args.against}", flush=True)
    print("=" * 70, flush=True)

    files = tracked(args.against, paths)
    if not files:
        die(f"no tracked artefacts under {paths}")
    print(f"[compare] {len(files)} tracked artefacts under {' '.join(paths)}", flush=True)

    all_diffs: list[repro.Diff] = []
    per_file: dict[str, int] = {}
    for path in files:
        diffs = compare_file(path, args.against, args.tolerance)
        counted = [d for d in diffs if not d.ignored]
        if counted:
            per_file[path] = len(counted)
        all_diffs.extend(diffs)

    for path in untracked(paths):
        all_diffs.append(repro.Diff("added", path, None, "untracked"))
        per_file[path] = per_file.get(path, 0) + 1

    summary = repro.summarise(all_diffs)
    if per_file:
        print(f"[compare] {len(per_file)} file(s) differ:", flush=True)
        for path, n in sorted(per_file.items(), key=lambda kv: -kv[1])[:args.max_print]:
            print(f"            {path}: {n} cell(s)", flush=True)
    if summary["by_field"]:
        fields = ", ".join(f"{k} x{v}" for k, v in list(summary["by_field"].items())[:8])
        print(f"[compare] counted differences by field: {fields}", flush=True)
    if summary["n_ignored"]:
        print(f"[compare] ignored run-time metadata: {summary['n_ignored']} cell(s) "
              f"({', '.join(sorted(repro.IGNORED_KEYS))})", flush=True)

    shown = 0
    for d in all_diffs:
        if d.ignored or shown >= args.max_print:
            continue
        print(f"            {d.kind}: {d.path}: {d.old!r} -> {d.new!r}", flush=True)
        shown += 1

    if summary["reproduces"]:
        print("[compare] VERDICT: REPRODUCES - every counted cell is identical", flush=True)
        print("[COMPARE OK]", flush=True)
        return 0
    print(f"[compare] VERDICT: DRIFT - {summary['n_counted']} cell(s) differ "
          f"(kinds: {summary['by_kind']})", flush=True)
    print("[COMPARE FAILED]", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
