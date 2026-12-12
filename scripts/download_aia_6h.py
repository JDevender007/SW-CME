"""Acquire the 6-hourly SDO/AIA synoptic imagery (193/211 A, H0000/H0600/H1200/H1800).

Why this exists (DEC-037): DEC-009 made the 6 h download conditional on the stage-18 AIA
gate failing; the gate returned `keep_daily_cadence` (`results/exp_07_aia_gate/aia_gate.json`,
`download_6h_justified = false`). On 2026-11-28 the user directed the acquisition directly.
Downloading data is not a result: no reported number changes, and the files land in their
own directories (`raw/SWP_193_6h`, `raw/SWP_211_6h`) so `vssc_sw.data.aia._discover()` --
which rglobs only `aia_193`/`aia_211` -- cannot pick them up and silently mix four
observations per date into the daily extraction (whose (date, channel) de-duplication
would then keep exactly one of the four).

The layout mirrors the daily corpus, down to the unpadded month/day directories:

    raw/SWP_193_6h/193/2015/6/1/AIA20150601_0600_0193.fits

URLs are deterministic (the archive is a static tree), so no listing crawl is needed:

    https://jsoc1.stanford.edu/data/aia/synoptic/YYYY/MM/DD/H{HH}00/AIA{YYYYMMDD}_{HH}00_{CH}.fits

`download_manifest_6h.csv` uses exactly the columns of `download_manifest_daily.csv` and is
rewritten atomically every `--flush-every` completions, so an interrupted run resumes by
skipping every file already recorded `verified` whose byte size still matches.

    python scripts/download_aia_6h.py --preflight   # probe availability + size, write nothing
    python scripts/download_aia_6h.py               # full acquisition (resumable)
    python scripts/download_aia_6h.py --limit 20    # smoke run over the first 20 pending files
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402

URL_BASE = "https://jsoc1.stanford.edu/data/aia/synoptic/"
SLOTS = (0, 6, 12, 18)          # 6-hourly cadence: H0000 H0600 H1200 H1800
CHANNELS = ("0193", "0211")     # same two channels as the daily corpus
MANIFEST_NAME = "download_manifest_6h.csv"
MANIFEST_COLUMNS = ["filename", "channel", "date", "url",
                    "expected_size", "actual_size", "status", "error", "timestamp"]
TIMEOUT = (10, 120)             # (connect, read) seconds
MAX_ATTEMPTS = 3
USER_AGENT = "isw-cme-v2/1.0 (research acquisition, DEC-037)"

_TLS = threading.local()
# Politeness gap applied before every request (set by run() from --delay). The archive
# stopped delivering bodies mid-run on 2026-11-28 after ~11k requests / 13 GB (DEC-037),
# so restarts pace themselves instead of immediately re-hammering it.
_REQ_DELAY = 0.0


def _log(msg: str, log_file: Path | None = None) -> None:
    print(msg, flush=True)
    if log_file is not None:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def url_for(d: date, hour: int, channel: str) -> str:
    """Deterministic archive URL for one synoptic FITS file."""
    return (f"{URL_BASE}{d.year:04d}/{d.month:02d}/{d.day:02d}/H{hour:02d}00/"
            f"AIA{d:%Y%m%d}_{hour:02d}00_{channel}.fits")


def filename_for(d: date, hour: int, channel: str) -> str:
    return f"AIA{d:%Y%m%d}_{hour:02d}00_{channel}.fits"


def local_path(dataset_root: Path, d: date, hour: int, channel: str) -> Path:
    """`raw/SWP_193_6h/193/YYYY/M/D/<file>` -- same unpadded month/day as the daily tree."""
    ch = str(int(channel))
    return (dataset_root / "raw" / f"SWP_{ch}_6h" / ch
            / f"{d.year:04d}" / str(d.month) / str(d.day) / filename_for(d, hour, channel))


def _session() -> requests.Session:
    s = getattr(_TLS, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": USER_AGENT})
        _TLS.session = s
    return s


def fits_magic_ok(path: Path) -> bool:
    """Cheap integrity check: a FITS file starts with a SIMPLE/XTENSION primary card."""
    try:
        with open(path, "rb") as f:
            head = f.read(80)
    except OSError:
        return False
    return head.startswith(b"SIMPLE  ") or head.startswith(b"XTENSION")


def fetch_one(url: str, dest: Path) -> tuple[str, int, int, str]:
    """Download one file. Returns (status, expected_size, actual_size, error).

    status: verified | missing | failed
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if _REQ_DELAY:
        time.sleep(_REQ_DELAY)
    last_err = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        tmp = dest.with_name(dest.name + ".part")
        try:
            r = _session().get(url, stream=True, timeout=TIMEOUT)
            if r.status_code == 404:
                r.close()
                return "missing", 0, 0, "HTTP 404"
            if r.status_code != 200:
                r.close()
                last_err = f"HTTP {r.status_code}"
                time.sleep(min(60.0, 5.0 * attempt))
                continue
            expected = int(r.headers.get("Content-Length") or 0)
            n = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    if chunk:
                        f.write(chunk)
                        n += len(chunk)
            r.close()
            if expected and n != expected:
                last_err = f"short read {n} != content-length {expected}"
                tmp.unlink(missing_ok=True)
                time.sleep(min(60.0, 5.0 * attempt))
                continue
            if not fits_magic_ok(tmp):
                last_err = "not a FITS file (magic mismatch)"
                tmp.unlink(missing_ok=True)
                time.sleep(min(60.0, 5.0 * attempt))
                continue
            os.replace(tmp, dest)
            return "verified", expected, n, ""
        except (requests.RequestException, OSError) as e:  # noqa: PERF203 - retry loop
            last_err = f"{type(e).__name__}: {e}"
            try:
                Path(dest.with_name(dest.name + ".part")).unlink(missing_ok=True)
            except OSError:
                pass
            time.sleep(min(60.0, 5.0 * attempt))
    return "failed", 0, 0, last_err


def load_manifest(path: Path) -> dict[str, dict]:
    """Previous run's rows keyed by filename (the filename encodes date+slot+channel)."""
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["filename"]: row for row in csv.DictReader(f) if row.get("filename")}


def save_manifest(path: Path, rows: dict[str, dict]) -> None:
    """Atomic rewrite: readers never see a half-written manifest.

    On Windows `os.replace` fails with PermissionError while any other
    process holds the destination open for reading -- and this project's own
    status CLI, report generators and ad-hoc polls read exactly this file.
    A single such collision aborted the progress loop on 2026-11-29 at
    17:00:41 (the run kept downloading but stopped recording), so the replace
    is retried with a backoff instead of propagating.
    """
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        for name in sorted(rows):
            w.writerow({k: rows[name].get(k, "") for k in MANIFEST_COLUMNS})
    last = ""
    for attempt in range(1, 11):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as e:      # reader holds the file open
            last = f"{type(e).__name__}: {e}"
            time.sleep(0.5 * attempt)
    # Leave the temp file in place (it is a complete manifest) rather than
    # lose the rows; the caller's exception handling records the failure.
    raise PermissionError(
        f"could not publish {path.name} after 10 attempts ({last}); "
        f"complete manifest left at {tmp.name}")


def daily_range(dataset_root: Path) -> tuple[date, date]:
    """Default range = the daily manifest's own date range (single source of truth)."""
    m = dataset_root / "download_manifest_daily.csv"
    if not m.exists():
        return date(2010, 5, 13), date(2025, 12, 31)
    with open(m, newline="", encoding="utf-8") as f:
        dates = [row["date"] for row in csv.DictReader(f) if row.get("date")]
    return date.fromisoformat(min(dates)), date.fromisoformat(max(dates))


def daily_bytes(dataset_root: Path) -> int:
    m = dataset_root / "download_manifest_daily.csv"
    if not m.exists():
        return 0
    with open(m, newline="", encoding="utf-8") as f:
        return sum(int(r["actual_size"]) for r in csv.DictReader(f)
                   if r.get("status") == "verified" and r.get("actual_size"))


def daterange(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d = date.fromordinal(d.toordinal() + 1)


def build_jobs(start: date, end: date) -> list[tuple[date, int, str]]:
    return [(d, h, ch) for d in daterange(start, end)
            for h in SLOTS for ch in CHANNELS]


def already_verified(row: dict | None, dest: Path) -> bool:
    """True when this file needs no download.

    Two reasons, in order of strength:

    1. The manifest records it ``verified`` and the file on disk still matches
       the recorded byte count -- content unchanged since verification.
    2. No manifest row at all, but the file exists at its final path.
       ``fetch_one`` calls ``os.replace(tmp, dest)`` only *after* the
       content-length check and the FITS magic check both pass, so a ``.fits``
       at its final path was verified by construction. This branch exists for
       rows a failed flush never recorded (see the PermissionError retry in
       ``save_manifest``): without it a resume re-downloads every file that
       landed while the manifest was stuck.

    A row that says ``failed`` or ``missing`` is trusted as-is even if a file
    happens to be present, so genuinely bad entries are retried rather than
    waved through.
    """
    try:
        if not dest.exists():
            return False
        if row:
            if row.get("status") != "verified":
                return False
            return dest.stat().st_size == int(row["actual_size"])
        # no row: fall back to the file being a non-trivial, well-formed FITS
        return dest.stat().st_size > 4096 and fits_magic_ok(dest)
    except (OSError, ValueError):
        return False


def preflight(start: date, end: date, dataset_root: Path) -> int:
    """Probe availability at both ends + the middle, fetch one real file, print an estimate."""
    probes = [start, date.fromordinal((start.toordinal() + end.toordinal()) // 2), end]
    # the daily corpus stops at its own end date; check whether the archive has the
    # remaining test-window days (2026-01-01..2026-01-10) before choosing --end.
    probes += [date(2026, 1, 5), date(2026, 1, 10)]
    print(f"[6h] preflight: probing {len(probes)} dates x {len(SLOTS)} slots x "
          f"{len(CHANNELS)} channels")
    missing = []
    for d in probes:
        for h in SLOTS:
            for ch in CHANNELS:
                url = url_for(d, h, ch)
                try:
                    r = _session().head(url, timeout=TIMEOUT, allow_redirects=True)
                    if r.status_code == 404:
                        missing.append(url)
                    elif r.status_code != 200:
                        # some static hosts reject HEAD; fall back to a streamed GET
                        g = _session().get(url, stream=True, timeout=TIMEOUT)
                        status = g.status_code
                        g.close()
                        if status != 200:
                            missing.append(f"{url} (HTTP {status})")
                except requests.RequestException as e:
                    missing.append(f"{url} ({type(e).__name__})")
        print(f"[6h]   {d.isoformat()} probed", flush=True)

    # one real download to prove the pipeline end to end
    sample_d = probes[1]
    sample_url = url_for(sample_d, 6, "0193")
    sample_dest = local_path(dataset_root, sample_d, 6, "0193")
    status, expected, actual, err = fetch_one(sample_url, sample_dest)
    print(f"[6h] sample download: {status} {sample_dest.name} "
          f"expected={expected} actual={actual} {err}")

    n_days = (end.toordinal() - start.toordinal()) + 1
    n_files = n_days * len(SLOTS) * len(CHANNELS)
    est = daily_bytes(dataset_root) * len(SLOTS)
    free = shutil.disk_usage(dataset_root).free
    print(f"[6h] range {start} .. {end} = {n_days} days -> {n_files} files "
          f"(4 slots x 2 channels)")
    print(f"[6h] size estimate {est / 1e9:.1f} GB (daily corpus x {len(SLOTS)}); "
          f"free on volume: {free / 1e9:.1f} GB")
    print(f"[6h] missing probes: {len(missing)}")
    for u in missing[:20]:
        print(f"[6h]   MISSING {u}")
    ok = status == "verified" and not missing
    print(f"[6h] preflight {'OK' if ok else 'PROBLEMS FOUND'}")
    return 0 if ok else 1


def run(args: argparse.Namespace) -> int:
    global _REQ_DELAY
    _REQ_DELAY = float(getattr(args, "delay", 0.0))
    P = paths()
    dataset_root = P["dataset_root"]
    log_dir = dataset_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "download_6h.log"
    manifest_path = dataset_root / (getattr(args, "manifest", None) or MANIFEST_NAME)

    start = date.fromisoformat(args.start) if args.start else daily_range(dataset_root)[0]
    end = date.fromisoformat(args.end) if args.end else daily_range(dataset_root)[1]
    if end < start:
        print("[6h] error: --end before --start")
        return 1

    jobs = build_jobs(start, end)
    rows = load_manifest(manifest_path)
    pending = []
    n_skip = 0
    n_recovered = 0
    for d, h, ch in jobs:
        fn = filename_for(d, h, ch)
        dest = local_path(dataset_root, d, h, ch)
        if already_verified(rows.get(fn), dest):
            n_skip += 1
            if fn not in rows:
                # Verified on disk but never recorded: a flush died while
                # another process held the manifest (2026-11-29 17:00:41).
                # Record it now, otherwise the run would skip the file yet
                # leave the manifest short by exactly those rows, and every
                # downstream count (status CLI, completion attestation) would
                # under-report a corpus that is actually on disk.
                try:
                    size = dest.stat().st_size
                except OSError:
                    continue
                rows[fn] = {
                    "filename": fn, "channel": ch, "date": d.isoformat(),
                    "url": url_for(d, h, ch),
                    "expected_size": size, "actual_size": size,
                    "status": "verified", "error": "",
                    "timestamp": datetime.now(UTC)
                    .isoformat(timespec="microseconds")
                    .replace("+00:00", "Z"),
                }
                n_recovered += 1
        else:
            pending.append((d, h, ch))
    if n_recovered:
        # publish immediately so the recovery survives even if nothing is
        # pending and this run returns below without another flush
        save_manifest(manifest_path, rows)
    if args.limit:
        pending = pending[: args.limit]

    est = daily_bytes(dataset_root) * len(SLOTS)
    free = shutil.disk_usage(dataset_root).free
    _log(f"[6h] range {start} .. {end}: {len(jobs)} files, {n_skip} already verified, "
         f"{len(pending)} to fetch; estimate {est / 1e9:.1f} GB, free {free / 1e9:.1f} GB",
         log_file)
    if n_recovered:
        _log(f"[6h] recovered {n_recovered} on-disk file(s) missing from the "
             f"manifest", log_file)
    if free < est + 5 * (1 << 30):
        _log("[6h] ABORT: not enough free space for the estimated corpus", log_file)
        return 1
    if not pending:
        _log("[6h] nothing to do", log_file)
        return 0

    t0 = time.time()
    n_ok = n_missing = n_failed = n_bytes = 0
    last_flush = time.time()

    def flush(force: bool = False) -> None:
        nonlocal last_flush
        if force or time.time() - last_flush >= 30:
            save_manifest(manifest_path, rows)
            last_flush = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for d, h, ch in pending:
            fn = filename_for(d, h, ch)
            url = url_for(d, h, ch)
            dest = local_path(dataset_root, d, h, ch)
            futs[ex.submit(fetch_one, url, dest)] = (fn, d, h, ch, url, dest)

        for i, fut in enumerate(as_completed(futs), 1):
            fn, d, h, ch, url, dest = futs[fut]
            try:
                status, expected, actual, err = fut.result()
            except Exception as e:  # noqa: BLE001 - a worker crash must not kill the run
                status, expected, actual, err = "failed", 0, 0, f"{type(e).__name__}: {e}"
            stamp = datetime.now(UTC).isoformat(timespec="microseconds") \
                .replace("+00:00", "Z")
            rows[fn] = {"filename": fn, "channel": ch, "date": d.isoformat(), "url": url,
                        "expected_size": expected, "actual_size": actual,
                        "status": status, "error": err, "timestamp": stamp}
            if status == "verified":
                n_ok += 1
                n_bytes += actual
            elif status == "missing":
                n_missing += 1
            else:
                n_failed += 1
                # failures are rare and actionable (throttling shows up here first),
                # so they are logged immediately instead of at the next flush
                _log(f"[6h] FAILED {fn}: {err}", log_file)
            if i % 250 == 0:
                flush()
                elapsed = time.time() - t0
                rate = n_ok / elapsed if elapsed > 0 else 0.0
                mbps = n_bytes / elapsed / 1e6 if elapsed > 0 else 0.0
                eta_min = (len(pending) - i) / rate / 60 if rate > 0 else float("inf")
                _log(f"[6h] {i}/{len(pending)} ok={n_ok} missing={n_missing} "
                     f"failed={n_failed} {mbps:.1f} MB/s eta={eta_min:.1f} min", log_file)
    flush(force=True)

    elapsed = time.time() - t0
    _log(f"[6h] DONE fetched={n_ok} missing={n_missing} failed={n_failed} "
         f"bytes={n_bytes} ({n_bytes / 1e9:.2f} GB) elapsed={elapsed / 60:.1f} min "
         f"manifest={manifest_path.relative_to(ROOT)}", log_file)
    return 1 if n_failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Download 6-hourly AIA synoptic imagery (DEC-037)")
    ap.add_argument("--preflight", action="store_true",
                    help="probe availability and estimate size; write no manifest")
    ap.add_argument("--start", default=None, help="first date YYYY-MM-DD (default: daily manifest)")
    ap.add_argument("--end", default=None, help="last date YYYY-MM-DD (default: daily manifest)")
    ap.add_argument("--workers", type=int, default=6, help="parallel connections (default 6)")
    ap.add_argument("--delay", type=float, default=0.0,
                    help="seconds to wait before each request (politeness gap, default 0)")
    ap.add_argument("--limit", type=int, default=0, help="stop after N pending files (smoke test)")
    ap.add_argument("--manifest", default=None,
                    help="manifest filename under the dataset root (default: "
                         "download_manifest_6h.csv). Parallel shard downloaders must "
                         "each use their own copy (e.g. download_manifest_6h_shard1.csv) "
                         "so concurrent flushes cannot clobber each other's rows; the "
                         "autopilot merges shard manifests back afterwards.")
    args = ap.parse_args()

    dataset_root = paths()["dataset_root"]
    start = date.fromisoformat(args.start) if args.start else daily_range(dataset_root)[0]
    end = date.fromisoformat(args.end) if args.end else daily_range(dataset_root)[1]

    if args.preflight:
        return preflight(start, end, dataset_root)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
