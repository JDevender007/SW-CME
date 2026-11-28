"""Supervisor: keep the 6-hourly AIA acquisition (DEC-037) moving without hammering.

What happened on 2026-11-28: after ~11k requests / 13 GB the archive (jsoc1.stanford.edu)
kept answering HEAD and 200 responses but stopped delivering response bodies, so every
download attempt died on a read timeout while six workers churned through retries. Left
alone the run would have hammered a throttling server and written thousands of `failed`
rows. This supervisor:

  1. pauses the acquisition (the caller stops the running downloader),
  2. probes gently -- one ranged GET every PROBE_INTERVAL_S, single connection,
  3. relaunches `download_aia_6h.py` only when a probe actually receives a full 64 KiB,
     with fewer workers and a politeness delay so the stall does not re-trigger,
  4. repeats if the downloader exits non-zero (files still failing), with a cooldown,
  5. stops after MAX_CYCLES cycles or MAX_TOTAL_HOURS of wall time.

The downloader is resumable from `download_manifest_6h.csv`, so every restart skips the
files already verified; nothing is re-downloaded or deleted.

    python scripts/resume_aia_6h.py            # normal operation (background)
    python scripts/resume_aia_6h.py --probe-only  # one probe, print result, exit
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from vssc_sw.config import paths  # noqa: E402

import download_aia_6h as dl  # noqa: E402

PROBE_TARGETS = [  # a few files across the pending frontier; any success proves the path works
    ("2014-04-05", 0, "0193"),
    ("2014-04-05", 6, "0211"),
    ("2014-04-05", 12, "0193"),
]
PROBE_INTERVAL_S = 90.0        # gap between probes while waiting
PROBE_TIMEOUT = (10, 30)       # (connect, read)
PROBE_MIN_BYTES = 65536        # a probe counts as healthy only if this many bytes arrive
PROBE_MAX_WAIT_MIN = 90        # give up on one wait phase after this long
COOLDOWN_S = 600.0             # after a downloader run that still failed
MAX_CYCLES = 6
MAX_TOTAL_H = 12.0
WORKERS = 3                    # gentler than the original 6
DELAY = 0.5                    # politeness gap per request


def _log(msg: str, log_file: Path) -> None:
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    line = f"[supervisor] {stamp} {msg}"
    print(line, flush=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def probe() -> tuple[bool, str]:
    """One ranged GET against a single file. Healthy = PROBE_MIN_BYTES arrive in time."""
    last = ""
    for d_s, h, ch in PROBE_TARGETS:
        dd = date.fromisoformat(d_s)
        url = dl.url_for(dd, h, ch)
        try:
            t0 = time.time()
            r = dl._session().get(url, headers={"Range": "bytes=0-65535"},
                                  stream=True, timeout=PROBE_TIMEOUT)
            n = 0
            for chunk in r.iter_content(1 << 16):
                n += len(chunk)
                if n >= PROBE_MIN_BYTES:
                    break
            r.close()
            el = time.time() - t0
            if r.status_code in (200, 206) and n >= PROBE_MIN_BYTES:
                return True, f"{n} bytes in {el:.1f}s from {d_s} H{h:02d} {ch}"
            last = f"{d_s} H{h:02d} {ch}: status={r.status_code} bytes={n} in {el:.1f}s"
        except (requests.RequestException, OSError) as e:
            last = f"{d_s} H{h:02d} {ch}: {type(e).__name__}"
    return False, last


def wait_healthy(log_file: Path, deadline_s: float) -> bool:
    """Probe until the archive delivers bodies again or the deadline passes."""
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        ok, detail = probe()
        if ok:
            _log(f"archive healthy: {detail}", log_file)
            return True
        waited = (time.time() - t0) / 60.0
        _log(f"still throttled after {waited:.0f} min ({detail}); "
             f"next probe in {PROBE_INTERVAL_S:.0f}s", log_file)
        time.sleep(PROBE_INTERVAL_S)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Pause-and-resume supervisor for the 6 h AIA download")
    ap.add_argument("--probe-only", action="store_true", help="probe once, print, exit")
    args = ap.parse_args()

    P = paths()
    log_dir = P["dataset_root"] / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "download_6h_supervisor.log"

    if args.probe_only:
        ok, detail = probe()
        print(f"healthy={ok} {detail}")
        return 0 if ok else 1

    t_start = time.time()
    for cycle in range(1, MAX_CYCLES + 1):
        if (time.time() - t_start) / 3600.0 > MAX_TOTAL_H:
            _log(f"total runtime budget of {MAX_TOTAL_H} h reached; stopping", log_file)
            return 1
        _log(f"cycle {cycle}/{MAX_CYCLES}: waiting for the archive", log_file)
        if not wait_healthy(log_file, PROBE_MAX_WAIT_MIN * 60.0):
            _log(f"archive still unhealthy after {PROBE_MAX_WAIT_MIN} min; "
                 "cooling down before the next cycle", log_file)
            time.sleep(COOLDOWN_S)
            continue

        _log(f"cycle {cycle}: resuming downloader "
             f"(workers={WORKERS}, delay={DELAY}s)", log_file)
        rc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "download_aia_6h.py"),
             "--end", "2026-01-10", "--workers", str(WORKERS), "--delay", str(DELAY)],
            cwd=str(ROOT)).returncode
        if rc == 0:
            _log("download complete (downloader exit 0)", log_file)
            return 0
        _log(f"downloader exited with code {rc}; cooling down "
             f"{COOLDOWN_S:.0f}s before re-probing", log_file)
        time.sleep(COOLDOWN_S)

    _log(f"gave up after {MAX_CYCLES} cycles", log_file)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
