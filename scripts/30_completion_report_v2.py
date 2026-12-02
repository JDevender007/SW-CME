"""Stage 30 - machine-verified completion report (DEC-038).

Runs the test suite, recomputes every attestation from the artefacts on disk
(``vssc_sw.v2.completion.collect``), then writes:

    results/exp_17_completion/completion.json        machine-readable twin
    results/exp_17_completion/pytest_output.txt      raw test-suite output
    reports/PROJECT_COMPLETION_REPORT.md             the human report

The markdown is rendered from the same JSON the checks run against, so the
document cannot disagree with its own evidence. Nothing is hand-written: each
row carries the project-relative artefact it was read from and an evidence
label. Exit code is non-zero when any required check fails, which includes a
red test suite.

Stage 30 runs last (after stage 27's ledger verification) and adds no Part D
rows to the claim ledger: it reports process state, and every row of it cites
its source artefact directly - there is no new result claim to ledger.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import completion as C  # noqa: E402


def run_tests(out: Path) -> dict:
    """Run the test suite once and keep its raw output as an artefact."""
    print("[tests] python -m pytest tests -q", flush=True)
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=str(ROOT),
    )
    body = proc.stdout or ""
    if proc.stderr:
        body += "\n[stderr]\n" + proc.stderr
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body, encoding="utf-8")
    res = C.parse_pytest(body)
    res["returncode"] = int(proc.returncode)
    res["seconds"] = round(time.time() - t0, 1)
    print(f"[tests] {res['passed']} passed, {res['failed']} failed, "
          f"{res['errors']} errors in {res['seconds']}s "
          f"(pytest exit {res['returncode']})", flush=True)
    return res


def run_static_gates(json_out: Path, raw_out: Path) -> dict:
    """Run the two static gates CI runs (ruff, mypy) and keep their result.

    The verdict is recorded, not asserted: a non-zero exit is reported as the
    K-12 detail and fails stage 30 through the same path as a red test suite.
    """
    res: dict = {}
    body: list[str] = []
    for name, cmd in (("ruff", [sys.executable, "-m", "ruff", "check", "."]),
                      ("mypy", [sys.executable, "-m", "mypy", "src/vssc_sw"])):
        print(f"[gate] python -m {name}", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", cwd=str(ROOT))
        secs = round(time.time() - t0, 1)
        out_text = (proc.stdout or "") + (proc.stderr or "")
        res[name] = {"returncode": int(proc.returncode), "seconds": secs}
        body.append(f"===== {name} (exit {proc.returncode}, {secs}s) =====\n"
                    f"{out_text}")
        print(f"[gate] {name}: exit {proc.returncode} in {secs}s", flush=True)
    res["ok"] = all(res[k]["returncode"] == 0 for k in ("ruff", "mypy"))
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    raw_out.write_text("\n".join(body), encoding="utf-8")
    return res


def main() -> int:
    P = paths()
    out_dir = P["results"] / "exp_17_completion"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("STAGE 30 - completion report (machine-verified attestations)", flush=True)
    print("=" * 70, flush=True)

    json_path = out_dir / "completion.json"
    pytest_out = out_dir / "pytest_output.txt"

    # Pass 1, governance only: the suite asserts that generated artefacts agree with
    # their sources (tests/test_artefact_integrity.py checks A-001 against the
    # decision log), so the artefact must already reflect the current sources or
    # K-11 would fail on a bookkeeping change. The suite result in this pass is the
    # previous run's raw output; pass 2 overwrites it with the run below.
    if pytest_out.exists():
        json_path.write_text(json.dumps(C.collect(), indent=2), encoding="utf-8")
        print("[attest] refreshed governance attestations before running the suite",
              flush=True)

    pytest_res = run_tests(pytest_out)
    static_res = run_static_gates(out_dir / "static_gates.json",
                                  out_dir / "static_gates.txt")
    report = C.collect(pytest_result=pytest_res, static_result=static_res)
    report["pytest"] = pytest_res
    report["static"] = static_res

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path = P["reports"] / "PROJECT_COMPLETION_REPORT.md"
    md_path.write_text(C.render(report), encoding="utf-8")

    print(f"[attest] {report['n_attestations']} attestations, "
          f"{report['n_checks']} checks ({report['n_checks_passed']} passed), "
          f"{len(report['gaps'])} documented gaps", flush=True)
    for c in report["checks"]:
        if not c["ok"]:
            print(f"[attest] FAIL {c['id']} {c['name']}: {c['detail']}", flush=True)
    print(f"[attest] wrote {C.rel(json_path)} and {C.rel(md_path)}", flush=True)

    if report["verdict"] != "PASS":
        print("[attest] FAILED: see the failing checks above", flush=True)
        return 1
    print("STAGE 30 OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
