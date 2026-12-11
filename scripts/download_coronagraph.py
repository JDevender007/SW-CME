"""Acquire coronagraph frames from the Helioviewer API (DEC-070, step S-06).

Why this exists: audit row N-01 recorded SOHO/LASCO C2/C3 and STEREO COR1/COR2
as the last unacquired prompt dataset (sections 1.5, 2, 3, 5D, 7). Step S-05
probed every candidate archive and only the Helioviewer API v2 answered:
SOHO `/data/archive/lasco/...` paths 404, the STEREO SSC image-search CGI
returns "No files found" since the FTP deactivation, ESA ESAC 503, the NRL
sharpp CGI 400, VSO resolves to those dead paths. DEC-070 freezes the scope
before any frame exists:

* instruments -- Tier 1: LASCO C2 (sourceId 4), LASCO C3 (5);
  Tier 2: STEREO-A COR1/COR2 (28/29), STEREO-B COR1/COR2 (30/31, data ends
  2014-09-27 so its targets stop there);
* window      -- 2010-01-01 .. 2026-01-10, one target per instrument per day
  at 00:00 UTC;
* tolerance   -- `getClosestImage` answers with the *nearest* frame whatever
  the distance (verified: a 2015-07-15 COR2-A target inside the STEREO-A
  conjunction returned the 2015-07-14 19:51 frame), so a sample is accepted
  only when the nearest observation is within 12 h; otherwise the manifest
  records a `gap` and nothing is downloaded;
* dedup       -- a repeated `image_id` is fetched once; later samples point
  at the same file;
* bytes       -- raw JP2 exactly as received (never re-encoded), validated on
  arrival: JP2 signature, cv2 decode, dimensions equal to the `width` and
  `height` `getClosestImage` reported;
* manifest    -- `download_manifest_coronagraph.csv`, rewritten atomically at
  least every 10 completions, so the run is resumable and every byte is
  attributable (same discipline as DEC-037/DEC-039);
* rate        -- 6 workers, >= 0.2 s delay per worker (DEC-092 amendment of the
  DEC-070 envelope, supervisor-directed 2026-12-11), exponential backoff on
  429/503 (max 5 attempts -> status `failed`);
* keyless     -- no API key exists or is needed.

The prompt's section 2 says FITS. The official FITS archives are unreachable
(recorded in DEC-070's alternatives), so the raw evidence stays JP2 and step
S-07 (`scripts/46_coronagraph_features.py`) converts validated frames to FITS
with provenance headers - a container conversion of the real pixels, never a
re-rendering.

    python scripts/download_coronagraph.py --dry-run          # plan, no network
    python scripts/download_coronagraph.py --tier 1 --limit 5 # smoke run
    python scripts/download_coronagraph.py --tier 1           # resumable pull
    python scripts/download_coronagraph.py --tier all         # tier 1 then 2
    python scripts/download_coronagraph.py --tier 1 --retry-gaps
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402

API = "https://api.helioviewer.org/v2"
MANIFEST_NAME = "download_manifest_coronagraph.csv"
MANIFEST_COLUMNS = ["sample_id", "instrument", "source_id", "target_date",
                    "image_id", "obs_time", "url", "file", "bytes", "sha256",
                    "status", "error", "timestamp"]

# --- DEC-070 frozen scope (a change requires a new decision row) -----------
WINDOW_START = date(2010, 1, 1)
WINDOW_END = date(2026, 1, 10)
TARGET_HOUR_UTC = 0          # one target per instrument per day at 00:00 UTC
TOLERANCE_H = 12             # nearest observation must be within 12 h
DELAY_S = 0.2                # minimum delay per worker (DEC-092 amendment of DEC-070)
MAX_WORKERS = 6              # DEC-092: amended from 2 for the supervised speed-up
MAX_ATTEMPTS = 5             # 429/503 retries before status `failed`
FLUSH_EVERY = 10             # atomic manifest rewrite at least every N done
TIMEOUT = (10, 120)          # (connect, read) seconds
USER_AGENT = "isw-cme-v2/1.0 (research acquisition, DEC-070)"

TIER1 = (("lasco_c2", 4, WINDOW_END), ("lasco_c3", 5, WINDOW_END))
TIER2 = (("stereo_a_cor1", 28, WINDOW_END),
         ("stereo_a_cor2", 29, WINDOW_END),
         ("stereo_b_cor1", 30, date(2014, 9, 27)),
         ("stereo_b_cor2", 31, date(2014, 9, 27)))

# First 12 bytes of every JPEG 2000 file: signature box "jP  " + XML box
# marker. Error payloads from the API are JSON/HTML and must never be stored
# as frames.
JP2_MAGIC = b"\x00\x00\x00\x0cjP  \r\n\x87\n"


def _log(msg: str, log_file: Path | None = None) -> None:
    print(msg, flush=True)
    if log_file is not None:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


# --- plan -----------------------------------------------------------------

def instruments(tier: str) -> tuple[tuple[str, int, date], ...]:
    if tier == "1":
        return TIER1
    if tier == "2":
        return TIER2
    if tier == "all":
        return TIER1 + TIER2
    raise ValueError(f"unknown tier {tier!r}")


def plan_samples(tier: str, start: date = WINDOW_START,
                 end: date = WINDOW_END) -> list[tuple[str, int, date]]:
    """(instrument, source_id, target_date) for every sample in the tier."""
    out: list[tuple[str, int, date]] = []
    for name, sid, last in instruments(tier):
        d = start
        stop = min(end, last)
        while d <= stop:
            out.append((name, sid, d))
            d += timedelta(days=1)
    return out


def sample_id(instrument: str, d: date) -> str:
    return f"{instrument}_{d.isoformat()}"


def target_datetime(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, TARGET_HOUR_UTC,
                    tzinfo=UTC)


# --- API ------------------------------------------------------------------

def closest_url(d: date, source_id: int) -> str:
    """Keyless request URL -- safe to store in the manifest and print."""
    stamp = target_datetime(d).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"{API}/getClosestImage/?date={stamp}&sourceId={source_id}"


def jp2_url(d: date, source_id: int) -> str:
    stamp = target_datetime(d).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"{API}/getJP2Image/?date={stamp}&sourceId={source_id}"


def _get(url: str) -> requests.Response:
    return requests.get(url, headers={"User-Agent": USER_AGENT},
                        timeout=TIMEOUT)


def _backoff(attempt: int, resp: requests.Response | None,
             log_file: Path | None = None) -> None:
    retry_after = resp.headers.get("Retry-After") if resp is not None else None
    if retry_after and retry_after.isdigit():
        wait = min(int(retry_after), 120)
    else:
        wait = min(2 ** attempt, 60)
    _log(f"[coronagraph] backoff {wait}s (attempt {attempt + 1})",
         log_file)
    time.sleep(wait)


def fetch_json(url: str, log_file: Path | None = None) -> dict:
    """GET a JSON object with backoff on 429/503; raises after MAX_ATTEMPTS."""
    last = ""
    for attempt in range(MAX_ATTEMPTS):
        try:
            r = _get(url)
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(min(2 ** attempt, 30))
            continue
        if r.status_code in (429, 503):
            _backoff(attempt, r, log_file)
            last = f"HTTP {r.status_code}"
            continue
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, dict):
            raise ValueError(f"unexpected JSON payload from {url}")
        return data
    raise RuntimeError(f"give up after {MAX_ATTEMPTS} attempts: {last}")


def fetch_bytes(url: str, log_file: Path | None = None) -> bytes:
    last = ""
    for attempt in range(MAX_ATTEMPTS):
        try:
            r = _get(url)
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(min(2 ** attempt, 30))
            continue
        if r.status_code in (429, 503):
            _backoff(attempt, r, log_file)
            last = f"HTTP {r.status_code}"
            continue
        r.raise_for_status()
        return r.content
    raise RuntimeError(f"give up after {MAX_ATTEMPTS} attempts: {last}")


def parse_obs_time(value: str) -> datetime:
    """`getClosestImage` answers 'YYYY-MM-DD HH:MM:SS' (UTC, no zone)."""
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(
        tzinfo=UTC)


def within_tolerance(d: date, obs_time: datetime) -> bool:
    delta = abs((obs_time - target_datetime(d)).total_seconds())
    return delta <= TOLERANCE_H * 3600


# --- validation -----------------------------------------------------------

def is_jp2(payload: bytes) -> bool:
    return payload[:12] == JP2_MAGIC


def decode_ok(payload: bytes, width: int, height: int) -> bool:
    """The frame must decode and have the size `getClosestImage` promised."""
    import cv2

    arr = cv2.imdecode(np.frombuffer(payload, np.uint8),
                       cv2.IMREAD_UNCHANGED)
    if arr is None:
        return False
    return arr.shape[1] == width and arr.shape[0] == height


def sha256_hex(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def rel(p: Path) -> str:
    """Project-relative POSIX path -- manifests must never carry a drive letter."""
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:  # pragma: no cover - inputs live inside the project
        return p.name


# --- manifest -------------------------------------------------------------

def load_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["sample_id"]: row for row in csv.DictReader(f)
                if row.get("sample_id")}


def save_manifest(path: Path, rows: dict[str, dict]) -> None:
    """Atomic rewrite: readers never see a half-written manifest.

    The temp name is unique per thread (DEC-092 race fix): at 6 workers two
    flushes can run concurrently, and a shared ``.tmp`` name made their
    ``os.replace`` calls collide with WinError 5 on Windows.
    """
    tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        for sid in sorted(rows):
            w.writerow({k: rows[sid].get(k, "") for k in MANIFEST_COLUMNS})
    # Windows: replace fails while another process (reader/antivirus) holds the
    # destination open; retry briefly instead of dying at 6 workers (DEC-092 era).
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.25)


def already_verified(row: dict | None, root: Path) -> bool:
    """Resume rule: `verified` + the file still present at the recorded size."""
    if not row or row.get("status") != "verified" or not row.get("file"):
        return False
    dest = root / row["file"]      # manifest paths are root-relative
    try:
        return dest.exists() and dest.stat().st_size == int(row["bytes"])
    except (OSError, ValueError):
        return False


# --- per-sample work ------------------------------------------------------

def dest_path(root: Path, instrument: str, obs_time: datetime,
              image_id: str) -> Path:
    return (root / instrument / f"{obs_time.year:04d}"
            / f"{obs_time:%Y-%m-%d_%H%M%S}_{image_id}.jp2")


def process_sample(instrument: str, source_id: int, d: date,
                   root: Path, rows: dict[str, dict], lock: threading.Lock,
                   log_file: Path | None = None,
                   seen: dict[str, str] | None = None) -> dict:
    """Resolve, validate and store one target; returns the manifest row."""
    sid = sample_id(instrument, d)
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    def finish(row: dict) -> dict:
        with lock:
            rows[sid] = row
        return row

    closest = fetch_json(closest_url(d, source_id), log_file)
    image_id = str(closest.get("id", ""))
    obs_raw = str(closest.get("date", ""))
    if not image_id or not obs_raw:
        return finish({"sample_id": sid, "instrument": instrument,
                       "source_id": str(source_id),
                       "target_date": d.isoformat(), "image_id": "",
                       "obs_time": "", "url": closest_url(d, source_id),
                       "file": "", "bytes": "", "sha256": "",
                       "status": "failed",
                       "error": "getClosestImage returned no id or date",
                       "timestamp": stamp})
    obs_time = parse_obs_time(obs_raw)

    if not within_tolerance(d, obs_time):
        return finish({"sample_id": sid, "instrument": instrument,
                       "source_id": str(source_id),
                       "target_date": d.isoformat(), "image_id": image_id,
                       "obs_time": obs_raw, "url": closest_url(d, source_id),
                       "file": "", "bytes": "", "sha256": "",
                       "status": "gap",
                       "error": (f"nearest observation {obs_raw} outside "
                                 f"+/-{TOLERANCE_H} h of target"),
                       "timestamp": stamp})

    # dedup: the very same frame already stored for another target
    if seen and image_id in seen:
        prev = rows.get(seen[image_id], {})
        return finish({"sample_id": sid, "instrument": instrument,
                       "source_id": str(source_id),
                       "target_date": d.isoformat(), "image_id": image_id,
                       "obs_time": obs_raw, "url": jp2_url(d, source_id),
                       "file": prev.get("file", ""), "bytes": prev.get("bytes", ""),
                       "sha256": prev.get("sha256", ""),
                       "status": "verified",
                       "error": f"duplicate of {seen[image_id]}",
                       "timestamp": stamp})

    payload = fetch_bytes(jp2_url(d, source_id), log_file)
    url = jp2_url(d, source_id)
    if not is_jp2(payload):
        return finish({"sample_id": sid, "instrument": instrument,
                       "source_id": str(source_id),
                       "target_date": d.isoformat(), "image_id": image_id,
                       "obs_time": obs_raw, "url": url, "file": "",
                       "bytes": "", "sha256": "", "status": "failed",
                       "error": "payload is not a JP2 file (API error body?)",
                       "timestamp": stamp})
    width, height = int(closest.get("width", 0)), int(closest.get("height", 0))
    if not decode_ok(payload, width, height):
        return finish({"sample_id": sid, "instrument": instrument,
                       "source_id": str(source_id),
                       "target_date": d.isoformat(), "image_id": image_id,
                       "obs_time": obs_raw, "url": url, "file": "",
                       "bytes": "", "sha256": "", "status": "failed",
                       "error": (f"decode/dimension check failed "
                                 f"(expected {width}x{height})"),
                       "timestamp": stamp})

    dest = dest_path(root, instrument, obs_time, image_id)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with lock:                      # two workers can race the same frame
        if not dest.exists():
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_bytes(payload)
            os.replace(tmp, dest)
    if seen is not None:
        seen[image_id] = sid
    return finish({"sample_id": sid, "instrument": instrument,
                   "source_id": str(source_id),
                   "target_date": d.isoformat(), "image_id": image_id,
                   "obs_time": obs_raw, "url": url,
                   "file": dest.relative_to(root).as_posix(),
                   "bytes": str(dest.stat().st_size),
                   "sha256": sha256_hex(payload), "status": "verified",
                   "error": "", "timestamp": stamp})


# --- runner ---------------------------------------------------------------

def check_rate_args(workers: int, delay: float) -> None:
    """The DEC-070 rate envelope is enforced, not merely documented."""
    if not 1 <= workers <= MAX_WORKERS:
        raise SystemExit(f"--workers must be in 1..{MAX_WORKERS}")
    if delay < DELAY_S:
        raise SystemExit(f"--delay must be >= {DELAY_S}s (DEC-070)")


def run(args: argparse.Namespace) -> int:
    P = paths()
    root = P["coronagraph_dir"]
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / MANIFEST_NAME
    log_file = P["logs"] / "download_coronagraph.log"
    rows = load_manifest(manifest_path)

    plan = plan_samples(args.tier, WINDOW_START, WINDOW_END)
    if args.tier == "2":
        # Tier 2 only after Tier 1 was fully attempted (DEC-070): a sample
        # with a manifest row reached a verdict (verified, gap or failed),
        # a sample without one is still pending.
        tier1 = {sample_id(n, d) for n, _, d in plan_samples("1")}
        pending = tier1 - set(rows)
        if pending:
            raise SystemExit(f"tier 1 incomplete ({len(pending)} samples "
                             "left); run --tier 1 first (DEC-070)")

    def finished(p: tuple[str, int, date]) -> bool:
        row = rows.get(sample_id(p[0], p[2]))
        if already_verified(row, root):
            return True
        # gaps are recorded facts; re-check them only on demand
        return bool(row and row.get("status") == "gap"
                    and not args.retry_gaps)

    todo = [p for p in plan if not finished(p)]
    n_pending = len(todo)      # counted BEFORE --limit truncates the queue
    if args.limit:
        todo = todo[:args.limit]

    _log(f"[coronagraph] tier {args.tier}: {len(plan)} planned, "
         f"{len(plan) - n_pending} resolved, {n_pending} to do"
         + (f" (fetching {len(todo)} this pass)" if args.limit else ""),
         log_file)
    if args.dry_run:
        for name, sid, d in plan[:5]:
            _log(f"  would fetch {name} {d} ({closest_url(d, sid)})", log_file)
        _log(f"[coronagraph] dry run: {len(todo)} samples would be fetched",
             log_file)
        return 0

    # image_id -> sample_id of the row that owns the file (dedup across runs)
    seen: dict[str, str] = {}
    for sid_key, r in rows.items():
        if r.get("status") == "verified" and r.get("image_id"):
            seen.setdefault(r["image_id"], sid_key)

    lock = threading.Lock()
    done = {"n": 0}
    failures = 0
    t0 = time.time()

    def work(item: tuple[str, int, date]) -> None:
        nonlocal failures
        name, source_id, d = item
        delay = args.delay
        try:
            row = process_sample(name, source_id, d, root, rows, lock,
                                 log_file, seen)
        except Exception as e:  # one bad sample must not kill the run
            with lock:
                rows[sample_id(name, d)] = {
                    "sample_id": sample_id(name, d), "instrument": name,
                    "source_id": str(source_id),
                    "target_date": d.isoformat(), "image_id": "",
                    "obs_time": "", "url": closest_url(d, source_id),
                    "file": "", "bytes": "", "sha256": "",
                    "status": "failed",
                    "error": f"{type(e).__name__}: {e}"[:300],
                    "timestamp": datetime.now(UTC).strftime(
                        "%Y-%m-%dT%H:%M:%SZ")}
            row = rows[sample_id(name, d)]
        with lock:
            done["n"] += 1
            if done["n"] % FLUSH_EVERY == 0:
                save_manifest(manifest_path, rows)
                _log(f"[coronagraph] {done['n']}/{len(todo)} "
                     f"({row['status']}) {row['sample_id']}", log_file)
        if row["status"] == "failed":
            failures += 1
        time.sleep(delay)

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for _ in pool.map(work, todo):
                pass
    except KeyboardInterrupt:
        _log("[coronagraph] interrupted - manifest saved", log_file)
    finally:
        with lock:
            save_manifest(manifest_path, rows)

    counts: dict[str, int] = {}
    for r in rows.values():
        counts[r.get("status", "?")] = counts.get(r.get("status", "?"), 0) + 1
    elapsed = time.time() - t0
    _log(f"[coronagraph] done in {elapsed / 3600:.2f} h: {counts}; "
         f"manifest {rel(manifest_path)}", log_file)
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Coronagraph acquisition (DEC-070)")
    ap.add_argument("--tier", choices=("1", "2", "all"), default="1")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--delay", type=float, default=DELAY_S)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--retry-gaps", action="store_true")
    args = ap.parse_args()
    check_rate_args(args.workers, args.delay)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
