"""Organize an FDM download of the AIA 6-hourly corpus into the repo layout.

Downloads are expected flat (or arbitrarily nested) in a staging directory
(e.g. E:\\AIA_6H_Downloads via Free Download Manager, URL list generated from
download_manifest_6h.csv). For every manifest row this script:

1. locates the file by filename anywhere under the staging directory,
2. verifies its byte size equals the manifest `expected_size`,
3. moves it into the corpus layout
   ``raw/SWP_{193,211}_6h/{channel}/{YYYY}/{M}/{D}/{filename}``
   (the DEC-037 layout the stage-35+ loaders glob), and
4. writes a JSON+CSV report under results/exp_51_aia6h_recovery/.

The frozen download manifests are read-only inputs and are never modified.
Run with --dry-run to audit a staging directory without moving anything.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/raw/SDO_AIA_Daily_Dataset/download_manifest_6h.csv"
CORPUS_ROOT = ROOT / "data/raw/SDO_AIA_Daily_Dataset/raw"
DATE_RE = re.compile(r"AIA(\d{4})(\d{2})(\d{2})_(\d{4})_(\d{3})\.fits$")


def dest_for(filename: str) -> Path:
    m = DATE_RE.search(filename)
    if not m:
        raise ValueError(f"unrecognised AIA filename: {filename}")
    year, month, day, _hhmm, ch = m.groups()
    return CORPUS_ROOT / f"SWP_{ch}_6h" / ch / year / str(int(month)) / str(int(day)) / filename


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate + organize AIA 6h FDM downloads (DEC-037 layout)")
    ap.add_argument("--staging", default=r"E:\AIA_6H_Downloads")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    staging = Path(args.staging)
    if not staging.exists():
        print(f"[organize] staging dir does not exist: {staging} (FDM download not started?)")
        return 1
    man = pd.read_csv(MANIFEST, low_memory=False)
    on_disk = {}
    for p in staging.rglob("*.fits"):
        on_disk.setdefault(p.name, []).append(p)

    ok = wrong_size = missing = 0
    moved: list[str] = []
    missing_rows = []
    for _, r in man.iterrows():
        fname = r["filename"]
        cands = on_disk.get(fname, [])
        # prefer a candidate already inside the corpus layout copy check first
        good = None
        for c in cands:
            try:
                if c.stat().st_size == int(r["expected_size"]):
                    good = c
                    break
            except OSError:
                continue
        if good is None and cands:
            wrong_size += 1
            missing_rows.append({"filename": fname, "reason": "size mismatch vs manifest"})
            continue
        if good is None:
            missing += 1
            missing_rows.append({"filename": fname, "reason": "not downloaded"})
            continue
        dest = dest_for(fname)
        already = dest.exists() and dest.stat().st_size == good.stat().st_size
        if not args.dry_run and not already:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(good), str(dest))
            moved.append(fname)
        ok += 1

    print(f"[organize] manifest={len(man)} ok={ok} wrong_size={wrong_size} missing={missing} "
          f"moved={len(moved)} dry_run={args.dry_run}")
    out_dir = ROOT / "results/exp_51_aia6h_recovery"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(missing_rows).to_csv(out_dir / "missing_or_bad.csv", index=False)
    with open(out_dir / "organize_summary.json", "w", encoding="utf-8") as f:
        json.dump({"staging": str(staging), "manifest_rows": int(len(man)),
                   "ok": ok, "wrong_size": wrong_size, "missing": missing,
                   "moved": len(moved), "dry_run": bool(args.dry_run)}, f, indent=2)
    return 0


if __name__ == "__main__":
    main()
