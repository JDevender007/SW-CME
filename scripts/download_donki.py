"""Acquire the NASA DONKI CME catalogue (DEC-012 -> DEC-039).

Why this exists: audit D-08 recorded DONKI as absent because the public
`DEMO_KEY` quota (30 requests/hour, 50/day) cannot cover the ~100 chunked
requests the project window needs. DEC-012 pre-approved the escalation
("escalate to a real key if the daily quota blocks the pull"); on 2026-11-29
the user supplied a real NASA API key, so the pull runs here.

Scope is deliberately narrow:

* endpoint  -- `CME` only. Its documented role is the cross-check of the CDAW
  catalogue (`docs/DATA_SOURCES.md`); GST/IPS/SEP are exposed by the same API
  but nothing in the ledger consumes them, so they are not acquired (FLR is
  not routed on api.nasa.gov at all -- it 404s at the gateway).
* results   -- acquisition only. No reported number changes and no cross-check
  is run here; comparing DONKI against CDAW is a separate, future experiment
  that would need its own pre-registration.

API facts verified by probing on 2026-11-29 (not assumed):

* `startDate`/`endDate` are inclusive and a range may not exceed 60 days
  ("Date range cannot exceed 60 days. You requested 730 days."), so the
  window is fetched in 60-day chunks;
* an empty range answers HTTP 200 with `[]` (verified for 1996/2000/2007-09),
  so "no events here" is recorded as `verified` with `records=0`, never as a
  failure;
* DONKI CME records begin 2010-05; the chunk before that is still requested so
  the manifest *records* the absence instead of assuming it;
* the registered-key rate limit is 2500/hour (response header), and 429 is
  honoured with `Retry-After`.

Key handling (DEC-039): the key comes from `vssc_sw.config.nasa_api_key()`
(process environment, then the per-user registry on Windows) and is never
written anywhere. DONKI carries it as an `api_key` query parameter, so the
manifest stores only the keyless URL and every exception string is scrubbed
before it reaches the manifest, the log or stdout.

    python scripts/download_donki.py --dry-run          # list the chunks, no network
    python scripts/download_donki.py --limit 3          # smoke run
    python scripts/download_donki.py                    # full window (resumable)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import nasa_api_key, paths  # noqa: E402

URL_BASE = "https://api.nasa.gov/DONKI/CME"
ENDPOINT = "CME"
MANIFEST_NAME = "download_manifest_donki.csv"
MANIFEST_COLUMNS = ["chunk_id", "endpoint", "start", "end", "url", "file",
                    "records", "bytes", "status", "error", "timestamp"]
# The API limit is on (end - start).days <= 60; we use 59 (60 inclusive days)
# so the chunk is legal under either reading of "60 days".
CHUNK_DAYS = 59
DEFAULT_START = date(2010, 1, 1)    # project data-window start (OMNI/AIA era)
DEFAULT_END = date(2026, 1, 10)     # test-window end
TIMEOUT = (10, 120)                 # (connect, read) seconds
MAX_ATTEMPTS = 3
USER_AGENT = "isw-cme-v2/1.0 (research acquisition, DEC-039)"


def _log(msg: str, log_file: Path | None = None) -> None:
    print(msg, flush=True)
    if log_file is not None:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def scrub(text: str, key: str | None) -> str:
    """Remove the API key from any string headed for a file, log or stdout."""
    if key:
        text = text.replace(key, "***")
    return text


def chunk_ranges(start: date, end: date) -> list[tuple[date, date]]:
    """Split [start, end] into inclusive windows of at most CHUNK_DAYS apart."""
    if end < start:
        raise ValueError(f"end {end} before start {start}")
    out = []
    s = start
    while s <= end:
        e = min(s + timedelta(days=CHUNK_DAYS), end)
        out.append((s, e))
        s = e + timedelta(days=1)
    return out


def url_for(s: date, e: date) -> str:
    """Keyless request URL -- safe to store in the manifest and print."""
    return (f"{URL_BASE}?startDate={s.isoformat()}&endDate={e.isoformat()}")


def authenticated(url: str, key: str) -> str:
    """Add the key at request time only; this string is never stored."""
    return f"{url}&api_key={key}"


def chunk_id(s: date, e: date) -> str:
    return f"{s.isoformat()}_{e.isoformat()}"


def local_path(donki_dir: Path, s: date, e: date) -> Path:
    return donki_dir / ENDPOINT / f"{chunk_id(s, e)}.json"


def rel(p: Path) -> str:
    """Project-relative POSIX path -- manifests must never carry a drive letter."""
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:  # pragma: no cover - inputs live inside the project
        return p.name


def load_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["chunk_id"]: row for row in csv.DictReader(f)
                if row.get("chunk_id")}


def save_manifest(path: Path, rows: dict[str, dict]) -> None:
    """Atomic rewrite: readers never see a half-written manifest."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        for cid in sorted(rows):
            w.writerow({k: rows[cid].get(k, "") for k in MANIFEST_COLUMNS})
    os.replace(tmp, path)


def already_verified(row: dict | None, dest: Path) -> bool:
    """Resume rule: `verified` + the file still present at the recorded size."""
    if not row or row.get("status") != "verified":
        return False
    try:
        return dest.exists() and dest.stat().st_size == int(row["bytes"])
    except (OSError, ValueError):
        return False


def validate_records(data: object, s: date, e: date) -> tuple[list, str]:
    """The payload must be a JSON list whose activityID dates fall in-window.

    The probe showed the API filters on the activityID date and includes both
    range ends, so anything outside the window means the API semantics changed
    and the chunk must not be silently accepted.
    """
    if not isinstance(data, list):
        return [], f"response is a {type(data).__name__}, expected a JSON list"
    bad = 0
    for rec in data:
        aid = str(rec.get("activityID", "")) if isinstance(rec, dict) else ""
        if len(aid) < 10 or not (s.isoformat() <= aid[:10] <= e.isoformat()):
            bad += 1
    if bad:
        return [], f"{bad}/{len(data)} records outside window " \
                   f"{s.isoformat()}..{e.isoformat()}"
    return data, ""


def fetch_chunk(session: requests.Session, s: date, e: date, key: str,
                delay: float, log_file: Path | None) -> tuple[str, int, int, str]:
    """Fetch one chunk. Returns (status, records, bytes, error).

    status: verified | failed | fatal (fatal = the key was rejected; the whole
    run stops because retrying cannot fix it).
    """
    url = url_for(s, e)
    if delay:
        time.sleep(delay)
    last_err = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            r = session.get(authenticated(url, key), timeout=TIMEOUT)
            if r.status_code in (401, 403):
                r.close()
                return "fatal", 0, 0, scrub(
                    f"HTTP {r.status_code}: the API key was rejected "
                    f"({r.text[:120]})", key)
            if r.status_code == 429:
                r.close()
                last_err = "HTTP 429 rate limited"
                time.sleep(60.0)
                continue
            if r.status_code == 400:
                body = scrub(r.text[:200], key)
                r.close()
                return "failed", 0, 0, f"HTTP 400 (not retried): {body}"
            if r.status_code != 200:
                r.close()
                last_err = f"HTTP {r.status_code}"
                time.sleep(min(60.0, 5.0 * attempt))
                continue
            try:
                data = r.json()
            except ValueError as ex:
                r.close()
                last_err = f"invalid JSON: {ex}"
                time.sleep(min(60.0, 5.0 * attempt))
                continue
            r.close()
            records, err = validate_records(data, s, e)
            if err:
                return "failed", 0, 0, err
            payload = json.dumps(records, indent=1).encode("utf-8")
            dest = local_path(paths()["donki_dir"], s, e)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(payload)
            os.replace(tmp, dest)
            return "verified", len(records), len(payload), ""
        except (requests.RequestException, OSError) as ex:
            last_err = scrub(f"{type(ex).__name__}: {ex}", key)
            time.sleep(min(60.0, 5.0 * attempt))
    return "failed", 0, 0, last_err


def run(args: argparse.Namespace) -> int:
    P = paths()
    donki_dir = P["donki_dir"]
    log_dir = donki_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "download_donki.log"
    manifest_path = donki_dir / MANIFEST_NAME

    key = nasa_api_key()
    if not key:
        print("[donki] ERROR: no NASA API key found. Set NASA_API_KEY "
              "(environment or per-user) and retry; DEMO_KEY cannot cover "
              "this window (DEC-012).")
        return 2

    start = date.fromisoformat(args.start) if args.start else DEFAULT_START
    end = date.fromisoformat(args.end) if args.end else DEFAULT_END
    chunks = chunk_ranges(start, end)

    if args.dry_run:
        print(f"[donki] {ENDPOINT} {start} .. {end}: {len(chunks)} chunks "
              f"of <= {CHUNK_DAYS + 1} inclusive days")
        for i, (s, e) in enumerate(chunks, 1):
            print(f"[donki]   {i:3d}. {chunk_id(s, e)}  {url_for(s, e)}")
        print(f"[donki] dry run: {len(chunks)} requests, nothing fetched")
        return 0

    rows = load_manifest(manifest_path)
    pending = [(s, e) for s, e in chunks
               if not already_verified(rows.get(chunk_id(s, e)),
                                       local_path(donki_dir, s, e))]
    if args.limit:
        pending = pending[: args.limit]
    n_skip = len(chunks) - len([1 for s, e in chunks
                                if not any(c == (s, e) for c in pending)])
    _log(f"[donki] {ENDPOINT} {start} .. {end}: {len(chunks)} chunks, "
         f"{n_skip} already verified, {len(pending)} to fetch", log_file)
    if not pending:
        _log("[donki] nothing to do", log_file)
        return 0

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    t0 = time.time()
    n_ok = n_failed = n_records = n_bytes = 0
    fatal = ""
    for i, (s, e) in enumerate(pending, 1):
        status, records, nbytes, err = fetch_chunk(
            session, s, e, key, float(args.delay), log_file)
        if status == "fatal":
            fatal = err
            _log(f"[donki] FATAL: {err}", log_file)
            break
        cid = chunk_id(s, e)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rows[cid] = {"chunk_id": cid, "endpoint": ENDPOINT,
                     "start": s.isoformat(), "end": e.isoformat(),
                     "url": url_for(s, e),          # keyless by construction
                     "file": rel(local_path(donki_dir, s, e)),
                     "records": records, "bytes": nbytes,
                     "status": status, "error": err, "timestamp": stamp}
        if status == "verified":
            n_ok += 1
            n_records += records
            n_bytes += nbytes
        else:
            n_failed += 1
            _log(f"[donki] FAILED {cid}: {err}", log_file)
        if i % 10 == 0:
            save_manifest(manifest_path, rows)
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0.0
            eta_min = (len(pending) - i) / rate / 60 if rate > 0 else float("inf")
            _log(f"[donki] {i}/{len(pending)} ok={n_ok} failed={n_failed} "
                 f"records={n_records} eta={eta_min:.1f} min", log_file)
    save_manifest(manifest_path, rows)

    elapsed = time.time() - t0
    _log(f"[donki] DONE fetched={n_ok} failed={n_failed} records={n_records} "
         f"bytes={n_bytes} elapsed={elapsed / 60:.1f} min "
         f"manifest={rel(manifest_path)}", log_file)
    if fatal:
        return 2
    return 1 if n_failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Acquire the NASA DONKI CME catalogue (DEC-012/DEC-039)")
    ap.add_argument("--start", default=None,
                    help=f"first date YYYY-MM-DD (default {DEFAULT_START})")
    ap.add_argument("--end", default=None,
                    help=f"last date YYYY-MM-DD (default {DEFAULT_END})")
    ap.add_argument("--delay", type=float, default=0.6,
                    help="seconds to wait before each request (default 0.6)")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after N pending chunks (smoke test)")
    ap.add_argument("--dry-run", action="store_true",
                    help="list the chunks and exit without fetching")
    args = ap.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
