"""Stage 01: validate + clean OMNI lag splits (read-only inputs) -> parquet copies."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vssc_sw.config import paths
from vssc_sw.data.omni import TARGET_COLS, load_splits


def main():
    P = paths()
    splits = load_splits()
    report = {"inputs": str(P["omni_lag_dir"]), "splits": {}, "issues_fixed": []}
    for name in ("train", "val", "test"):
        df = splits[name]["df"]
        out = P["processed"] / f"omni_lag_clean_{name}.parquet"
        df.to_parquet(out, index=False)
        report["splits"][name] = {
            "rows": len(df),
            "cols": len(df.columns),
            "start": str(df["timestamp_utc"].min()),
            "end": str(df["timestamp_utc"].max()),
            "n_features": splits["meta"]["n_features"] if name == "train" else None,
            "target_nonnull": {t: int(df[t].notna().sum()) for t in TARGET_COLS},
            "dup_timestamps": int(df["timestamp_utc"].duplicated().sum()),
            "out": str(out),
        }
    # MAJ-3 evidence: original CSV has duplicated proton_temperature_k header
    import csv as _csv
    raw_header = []
    with open(P["omni_lag_dir"] / "omni_train_lag.csv", newline="") as f:
        raw_header = next(_csv.reader(f))
    dups = [c for i, c in enumerate(raw_header) if c in raw_header[:i]]
    if dups:
        report["issues_fixed"].append(
            f"duplicate CSV header(s) {dups} removed on load (MAJ-3)")
    report["meta"] = splits["meta"]
    # CRIT-1 regression evidence: targets across horizons are NOT identical
    tr = splits["train"]["df"]
    import numpy as np
    same_1_3 = float(np.mean(tr["target_speed_1h"].to_numpy() == tr["target_speed_3h"].to_numpy()))
    same_1_6 = float(np.mean(tr["target_speed_1h"].to_numpy() == tr["target_speed_6h"].to_numpy()))
    report["target_distinctness"] = {
        "frac_equal_1h_3h": same_1_3, "frac_equal_1h_6h": same_1_6,
        "note": "must be < 1.0; identical targets would indicate CRIT-1",
    }
    with open(P["logs"] / "stage01_prepare_omni.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps({k: report[k] for k in ("splits", "issues_fixed", "target_distinctness")},
                     indent=2, default=str))
    print("STAGE 01 OK")


if __name__ == "__main__":
    main()
