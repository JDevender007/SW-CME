"""Acquire STEREO COR1/COR2 event-window frames (DEC-091).

Targets: for every primary-label CME event (177), STEREO-A COR1 (28) and COR2
(29) nearest frames to offsets 0/+6/+12/+24/+48 h from the catalogue
observation time; STEREO-B COR1 (30) / COR2 (31) additionally for events before
2014-09-27 (STEREO-B contact loss). A target is accepted only when the nearest
observation is within 3 h; otherwise it is recorded as a gap and nothing is
downloaded. Validation, dedup, hashing and atomic manifest discipline are the
DEC-070 ones, reused from download_coronagraph.py by import.

Manifest: data/raw/stereo/download_manifest_stereo_events.csv (DEC-070 columns
plus event_id/offset_h). Files: data/raw/stereo/{instrument}/{year}/...

    python scripts/download_stereo_events.py --dry-run
    python scripts/download_stereo_events.py            # resumable pull
    python scripts/download_stereo_events.py --limit 5  # smoke run
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load_dc():
    spec = importlib.util.spec_from_file_location(
        "download_coronagraph", ROOT / "scripts/download_coronagraph.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DC = _load_dc()

OFFSETS_H = (0, 6, 12, 24, 48)
TOLERANCE_H = 3.0
B_CUTOFF = "2014-09-27"
INSTRUMENTS_A = (("stereo_a_cor1", 28), ("stereo_a_cor2", 29))
INSTRUMENTS_B = (("stereo_b_cor1", 30), ("stereo_b_cor2", 31))
COLUMNS = DC.MANIFEST_COLUMNS + ["event_id", "offset_h"]
OUT_ROOT = ROOT / "data/raw/stereo"
MANIFEST = OUT_ROOT / "download_manifest_stereo_events.csv"


def plan_targets() -> list[dict]:
    from vssc_sw.config import paths
    from vssc_sw.v2.arrival import load_matched

    df = load_matched(paths()["cme_dir"], label_set="primary")
    targets = []
    for _, ev in df.iterrows():
        t0 = pd.Timestamp(ev["t"])
        insts = list(INSTRUMENTS_A)
        if str(t0.date()) < B_CUTOFF:
            insts += INSTRUMENTS_B
        for instrument, source_id in insts:
            for off in OFFSETS_H:
                targets.append({
                    "sample_id": f"{instrument}_{ev['event_id']}_p{off}h",
                    "instrument": instrument, "source_id": source_id,
                    "event_id": ev["event_id"], "offset_h": off,
                    "target_dt": t0 + pd.Timedelta(hours=int(off)),
                })
    return targets


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_rows() -> dict[str, dict]:
    if not MANIFEST.exists():
        return {}
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        return {r["sample_id"]: r for r in csv.DictReader(f)}


def _save_rows(rows: dict[str, dict]) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_name(MANIFEST.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows.values():
            w.writerow({c: r.get(c, "") for c in COLUMNS})
    os.replace(tmp, MANIFEST)


def _closest_url(target_dt, source_id: int) -> str:
    return f"{DC.API}/getClosestImage/?date={target_dt:%Y-%m-%dT%H:%M:%SZ}&sourceId={source_id}"


def _jp2_url(target_dt, source_id: int) -> str:
    return f"{DC.API}/getJP2Image/?date={target_dt:%Y-%m-%dT%H:%M:%SZ}&sourceId={source_id}"


def process(target: dict, rows: dict, lock: threading.Lock,
            seen: dict, delay: float) -> dict:
    sid = target["sample_id"]
    base = {"sample_id": sid, "instrument": target["instrument"],
            "source_id": str(target["source_id"]),
            "target_date": target["target_dt"].date().isoformat(),
            "event_id": target["event_id"], "offset_h": str(target["offset_h"])}
    stamp = _stamp()

    def finish(row: dict) -> dict:
        with lock:
            rows[sid] = row
        return row

    closest = DC.fetch_json(_closest_url(target["target_dt"], target["source_id"]))
    image_id = str(closest.get("id", ""))
    obs_raw = str(closest.get("date", ""))
    if not image_id or not obs_raw:
        return finish({**base, "image_id": "", "obs_time": "",
                       "url": _closest_url(target["target_dt"], target["source_id"]),
                       "file": "", "bytes": "", "sha256": "", "status": "failed",
                       "error": "getClosestImage returned no id or date",
                       "timestamp": stamp})
    obs_time = DC.parse_obs_time(obs_raw)
    delta_h = abs((obs_time - target["target_dt"].to_pydatetime()).total_seconds()) / 3600.0
    if delta_h > TOLERANCE_H:
        return finish({**base, "image_id": image_id, "obs_time": obs_raw,
                       "url": _closest_url(target["target_dt"], target["source_id"]),
                       "file": "", "bytes": "", "sha256": "", "status": "gap",
                       "error": f"nearest observation {obs_raw} is {delta_h:.1f} h from target",
                       "timestamp": stamp})
    key = (target["instrument"], image_id)
    if key in seen:
        prev = rows.get(seen[key], {})
        return finish({**base, "image_id": image_id, "obs_time": obs_raw,
                       "url": _jp2_url(target["target_dt"], target["source_id"]),
                       "file": prev.get("file", ""), "bytes": prev.get("bytes", ""),
                       "sha256": prev.get("sha256", ""), "status": "verified",
                       "error": f"duplicate of {seen[key]}", "timestamp": stamp})
    if delay:
        time.sleep(delay)
    payload = DC.fetch_bytes(_jp2_url(target["target_dt"], target["source_id"]))
    url = _jp2_url(target["target_dt"], target["source_id"])
    if not DC.is_jp2(payload):
        return finish({**base, "image_id": image_id, "obs_time": obs_raw, "url": url,
                       "file": "", "bytes": "", "sha256": "", "status": "failed",
                       "error": "payload is not a JP2 file (API error body?)",
                       "timestamp": stamp})
    width, height = int(closest.get("width", 0)), int(closest.get("height", 0))
    if not DC.decode_ok(payload, width, height):
        return finish({**base, "image_id": image_id, "obs_time": obs_raw, "url": url,
                       "file": "", "bytes": "", "sha256": "", "status": "failed",
                       "error": f"decode/dimension check failed (expected {width}x{height})",
                       "timestamp": stamp})
    dest = DC.dest_path(OUT_ROOT, target["instrument"], obs_time, image_id)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        if not dest.exists():
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_bytes(payload)
            os.replace(tmp, dest)
        seen[key] = sid
    return finish({**base, "image_id": image_id, "obs_time": obs_raw, "url": url,
                   "file": dest.relative_to(OUT_ROOT).as_posix(),
                   "bytes": str(dest.stat().st_size),
                   "sha256": DC.sha256_hex(payload), "status": "verified",
                   "error": "", "timestamp": stamp})


def main() -> int:
    ap = argparse.ArgumentParser(description="STEREO event-window acquisition (DEC-091)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--delay", type=float, default=0.2)
    args = ap.parse_args()

    targets = plan_targets()
    rows = _load_rows()
    seen = {}
    for sid, r in rows.items():
        if r.get("status") == "verified" and r.get("image_id"):
            seen[(r["instrument"], r["image_id"])] = sid
    todo = [t for t in targets
            if not (t["sample_id"] in rows and rows[t["sample_id"]].get("status") == "verified"
                    and rows[t["sample_id"]].get("file")
                    and (OUT_ROOT / rows[t["sample_id"]]["file"]).exists())]
    print(f"[stereo] {len(targets)} planned, {len(rows)} in manifest, {len(todo)} to do", flush=True)
    if args.limit:
        todo = todo[: args.limit]
    if args.dry_run:
        for t in todo[:5]:
            print(f"  would fetch {t['sample_id']} -> {_closest_url(t['target_dt'], t['source_id'])}")
        print(f"[stereo] dry run: {len(todo)} samples would be fetched")
        return 0

    lock = threading.Lock()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process, t, rows, lock, seen, args.delay) for t in todo]
        for fut in futs:
            row = fut.result()
            done += 1
            if done % 10 == 0:
                with lock:
                    _save_rows(rows)
                print(f"[stereo] {done}/{len(todo)} ({row['status']}) {row['sample_id']}", flush=True)
    with lock:
        _save_rows(rows)
    counts: dict[str, int] = {}
    for r in rows.values():
        counts[r.get("status", "?")] = counts.get(r.get("status", "?"), 0) + 1
    print(f"[stereo] done: {counts} manifest={MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
