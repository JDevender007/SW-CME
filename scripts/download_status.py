"""Terminal status interface for the 6-hourly AIA acquisition (DEC-037).

Project scope is research/Python only -- no website, dashboard, GUI, API or app -- so the
interface for watching the download is this command-line view. It is strictly read-only:
it parses the artefacts the downloader already writes (the manifest, the log, file sizes on
disk) and never touches the network or the running process, so it is safe to run at any
time, including while the acquisition is in flight.

    python scripts/download_status.py             # one-shot snapshot
    python scripts/download_status.py --watch     # live view, refreshes every 5 s
    python scripts/download_status.py --json      # machine-readable snapshot

Reported: percent complete (items and bytes), per-status item counts, bytes against the
estimated corpus size, recent transfer rate, elapsed time since the current session began,
an ETA with the projected finish time, the last file verified (the archive-date frontier),
and the downloader's own last progress line as a cross-check.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import download_aia_6h as dl  # noqa: E402  (same directory; reuses URL/manifest helpers)

from vssc_sw.config import paths  # noqa: E402

# `[6h] range 2010-05-13 .. 2026-01-10: 45776 files, 1 already verified, 45775 to fetch; ...`
HEADER_RE = re.compile(
    r"\[6h\] range (\d{4}-\d{2}-\d{2}) \.\. (\d{4}-\d{2}-\d{2}): (\d+) files, "
    r"(\d+) already verified, (\d+) to fetch")
# `[6h] 1250/45776 ok=1248 missing=2 failed=0 42.3 MB/s eta=17.8 min`
PROG_RE = re.compile(
    r"\[6h\] (\d+)/(\d+) ok=(\d+) missing=(\d+) failed=(\d+) "
    r"([\d.]+) MB/s eta=([\d.]+) min")
DONE_RE = re.compile(r"\[6h\] DONE fetched=(\d+) missing=(\d+) failed=(\d+) bytes=(\d+)")

GAP_S = 600.0          # a silent gap longer than this separates two download sessions
WINDOW = 500           # rows used for the "recent rate" estimate
STALE_S = 600.0        # manifest older than this (while work remains) is worth flagging
BAR_WIDTH = 40


def _parse_ts(s: str) -> datetime | None:
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def read_log(log_path: Path) -> dict:
    """Last header / progress / done line of the append-only downloader log."""
    out: dict = {"header": None, "progress": None, "done": None,
                 "header_line": -1, "done_line": -1}
    if not log_path.exists():
        return out
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if m := HEADER_RE.search(line):
                out["header"] = {"range_start": m.group(1), "range_end": m.group(2),
                                 "total": int(m.group(3)),
                                 "already_verified": int(m.group(4)),
                                 "to_fetch": int(m.group(5)), "line": i}
                out["header_line"] = i
            if m := PROG_RE.search(line):
                out["progress"] = {"done": int(m.group(1)), "total": int(m.group(2)),
                                   "ok": int(m.group(3)), "missing": int(m.group(4)),
                                   "failed": int(m.group(5)),
                                   "mb_s": float(m.group(6)),
                                   "eta_min": float(m.group(7)), "line": line.strip()}
            if m := DONE_RE.search(line):
                out["done"] = {"fetched": int(m.group(1)), "missing": int(m.group(2)),
                               "failed": int(m.group(3)), "bytes": int(m.group(4)),
                               "line": line.strip()}
                out["done_line"] = i
    return out


def _session_start(rows: list[dict]) -> datetime | None:
    """Start of the current run: the newest completion-cluster, split by a silent gap.

    The manifest keeps the original timestamp of files skipped on resume, so its rows span
    every session ever run; a gap longer than GAP_S separates them. With a single session
    this is simply the earliest timestamp.
    """
    ts = sorted(t for t in (_parse_ts(r.get("timestamp", "")) for r in rows) if t)
    if not ts:
        return None
    start = ts[-1]
    for _, cur in zip(ts[-1::-1], ts[-2::-1], strict=False):  # n vs n-1 by construction
        if (start - cur).total_seconds() > GAP_S:
            break
        start = cur
    return start


def collect() -> dict:
    """Build the full status dictionary (project-relative paths only)."""
    P = paths()
    root = P["dataset_root"]
    manifest = root / dl.MANIFEST_NAME
    log_path = root / "logs" / "download_6h.log"
    now = datetime.now(UTC)

    log = read_log(log_path)
    rows = list(dl.load_manifest(manifest).values()) if manifest.exists() else []

    counts = {"verified": 0, "missing": 0, "failed": 0}
    for r in rows:
        st = r.get("status", "")
        if st in counts:
            counts[st] += 1
    resolved = sum(counts.values())

    # total: the running downloader's own header wins; otherwise the daily-manifest range
    if log["header"]:
        total = log["header"]["total"]
        range_start, range_end = log["header"]["range_start"], log["header"]["range_end"]
    else:
        range_start, range_end = (d.isoformat() for d in dl.daily_range(root))
        total = len(dl.build_jobs(
            datetime.fromisoformat(range_start).date(), datetime.fromisoformat(range_end).date()))
    total = max(total, resolved)
    pending = max(0, total - resolved)

    bytes_done = sum(int(r.get("actual_size") or 0) for r in rows
                     if r.get("status") == "verified")
    bytes_estimate = dl.daily_bytes(root) * len(dl.SLOTS)

    # recent rate from the newest completion timestamps (not the whole session average)
    rate_items = rate_bytes = None
    newest = sorted(rows, key=lambda r: r.get("timestamp", ""))[-WINDOW:]
    # an absent or empty manifest is a valid state (nothing downloaded yet), not
    # an error: with no rows there is no rate, and every rate/ETA field stays None
    t0 = _parse_ts(newest[0].get("timestamp", "")) if newest else None
    t1 = _parse_ts(newest[-1].get("timestamp", "")) if newest else None
    if t0 and t1 and len(newest) >= 2:
        span = (t1 - t0).total_seconds()
        if span >= 5.0:
            rate_items = (len(newest) - 1) / span
            b = sum(int(r.get("actual_size") or 0) for r in newest
                    if r.get("status") == "verified")
            rate_bytes = b / span

    session_start = _session_start(rows)
    elapsed_s = (now - session_start).total_seconds() if session_start else None

    eta_s = pending / rate_items if (rate_items and rate_items > 0) else None
    if eta_s is None and log["progress"]:          # fall back to the downloader's own ETA
        eta_s = log["progress"]["eta_min"] * 60.0
    finish_at = now.timestamp() + eta_s if eta_s is not None else None

    last_row = max(rows, key=lambda r: r.get("timestamp", "")) if rows else None
    last_file = last_row.get("filename") if last_row else None
    last_date = last_row.get("date") if last_row else None

    manifest_age = (now.timestamp() - manifest.stat().st_mtime) if manifest.exists() else None
    finished = (log["done"] is not None and log["done_line"] > log["header_line"]) \
        or pending == 0
    health = "n/a"
    if not finished and manifest_age is not None:
        health = "ok" if manifest_age <= STALE_S else "stale"

    # pause/resume state written by scripts/resume_aia_6h.py, if it has ever run
    sup_log = root / "logs" / "download_6h_supervisor.log"
    control_note = None
    if sup_log.exists():
        sup_lines = [line for line in sup_log.read_text(encoding="utf-8",
                                                        errors="replace").splitlines()
                     if line.strip()]
        if sup_lines:
            control_note = sup_lines[-1].replace("[supervisor] ", "", 1)

    return {
        "status": "complete" if finished else ("running" if rows or log["header"]
                                               else "not_started"),
        "health": health,
        "checked_at": now.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "range_start": range_start,
        "range_end": range_end,
        "total": total,
        "resolved": resolved,
        "pending": pending,
        "counts": counts,
        "progress": resolved / total if total else 0.0,
        "bytes_done": bytes_done,
        "bytes_estimate": bytes_estimate,
        "bytes_progress": (bytes_done / bytes_estimate) if bytes_estimate else 0.0,
        "rate_items_s": rate_items,
        "rate_bytes_s": rate_bytes,
        "session_start": session_start.isoformat(timespec="seconds").replace("+00:00", "Z")
        if session_start else None,
        "elapsed_s": elapsed_s,
        "eta_s": eta_s,
        "finish_at": datetime.fromtimestamp(finish_at, tz=UTC)
        .isoformat(timespec="seconds").replace("+00:00", "Z") if finish_at else None,
        "last_file": last_file,
        "last_file_date": last_date,
        "manifest_rel": manifest.relative_to(ROOT).as_posix(),
        "log_rel": log_path.relative_to(ROOT).as_posix(),
        "manifest_age_s": manifest_age,
        "control_note": control_note,
        "downloader_line": log["progress"]["line"] if log["progress"] else None,
        "done_line": log["done"]["line"] if log["done"] else None,
    }


def fmt_dur(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    s = int(max(0, seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h} h {m:02d} m"
    if m:
        return f"{m} m {sec:02d} s"
    return f"{sec} s"


def _bar(frac: float) -> str:
    filled = int(round(max(0.0, min(1.0, frac)) * BAR_WIDTH))
    return "[" + "#" * filled + "." * (BAR_WIDTH - filled) + "]"


def render(s: dict) -> str:
    c = s["counts"]
    rate_mb = f"{s['rate_bytes_s'] / 1e6:.1f} MB/s" if s["rate_bytes_s"] else "unknown"
    rate_it = f"{s['rate_items_s']:.1f} files/s" if s["rate_items_s"] else "unknown"
    age = "n/a" if s["manifest_age_s"] is None else f"{s['manifest_age_s']:.0f} s ago"
    lines = [
        "=" * 62,
        " AIA 6-hourly acquisition status (DEC-037)",
        "=" * 62,
        f" range            {s['range_start']} .. {s['range_end']}  ({s['total']:,} files)",
        f" progress         {_bar(s['progress'])} {100 * s['progress']:.1f}%"
        f"  ({s['resolved']:,} resolved)",
        f"   verified       {c['verified']:,}",
        f"   missing              {c['missing']:,}   (archive has no such file)",
        f"   failed               {c['failed']:,}   (network/verify error)",
        f"   pending         {s['pending']:,}",
        f" bytes            {s['bytes_done'] / 1e9:.1f} / {s['bytes_estimate'] / 1e9:.1f} GB"
        f"  ({100 * s['bytes_progress']:.1f}%)",
        f" rate (recent)    {rate_mb}   {rate_it}",
        f" elapsed          {fmt_dur(s['elapsed_s'])}"
        + (f"   (session start {s['session_start'][11:19]} UTC)"
           if s["session_start"] else ""),
        f" ETA              {fmt_dur(s['eta_s'])}"
        + (f"   -> finish ~{s['finish_at'][11:19]} UTC"
           if s["finish_at"] else ""),
        f" frontier         {s['last_file'] or 'none yet'}"
        + (f"  ({s['last_file_date']})" if s["last_file_date"] else ""),
        f" manifest         {s['manifest_rel']}  updated {age}  health: {s['health']}",
    ]
    if s["downloader_line"]:
        lines.append(f" downloader       {s['downloader_line']}")
    if s.get("control_note"):
        lines.append(f" control          {s['control_note']}")
    if s["done_line"]:
        lines.append(f" done             {s['done_line']}")
    lines.append(f" status           {s['status'].upper()}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Read-only status view for the 6 h AIA download (DEC-037)")
    ap.add_argument("--watch", action="store_true",
                    help="refresh in place until interrupted (interactive terminal only)")
    ap.add_argument("--interval", type=float, default=5.0,
                    help="refresh interval in seconds for --watch (default 5)")
    ap.add_argument("--json", action="store_true", help="print one JSON snapshot and exit")
    args = ap.parse_args()

    if args.watch and not sys.stdout.isatty():
        print("--watch needs an interactive terminal; run a one-shot snapshot instead")
        return 1

    if args.json:
        print(json.dumps(collect(), indent=2, default=str))
        return 0

    if not args.watch:
        print(render(collect()))
        return 0

    try:
        while True:
            os.system("cls" if os.name == "nt" else "clear")
            print(render(collect()))
            print(f"\n refreshing every {args.interval:.0f} s -- Ctrl+C to stop")
            time.sleep(max(1.0, args.interval))
    except KeyboardInterrupt:
        print("\nstopped")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
