"""CDAW <-> DONKI catalogue cross-check (DEC-041, pre-registered 2026-11-29).

Pure functions only: the stage script wires them to paths and artefacts. Every
rule below is fixed by DEC-041 *before* any comparison was run, so none of it
may be changed in response to an outcome -- a change requires a new DEC row.

Rules implemented here:

* window 2010-01-01 .. 2026-01-10 (inclusive), the project window;
* one DONKI analysis per record: ``isMostAccurate == True`` else the first;
* matching: |CDAW observation_time - DONKI startTime| <= 6 h, greedy one-to-one
  by ascending |dt|, ties broken by activityID;
* sensitivity at +/-1 h and +/-12 h reported regardless of outcome;
* categories: matched / cdaw_only / donki_only -- neither catalogue is treated
  as ground truth for the other;
* wide/halo agreement: CDAW ``is_halo`` vs DONKI ``halfAngle >= 60 deg``
  (operational definition, DEC-041), also reported at >= 90 deg.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW_START = pd.Timestamp("2010-01-01", tz="UTC")
WINDOW_END = pd.Timestamp("2026-01-10 23:59:59", tz="UTC")
PRIMARY_TOL_H = 6.0
SENSITIVITY_TOL_H = (1.0, 6.0, 12.0)
HALO_ANGLES = (60.0, 90.0)


# --------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------

def load_cdaw(path: Path) -> pd.DataFrame:
    """CDAW catalogue restricted to the pre-registered window (source untouched)."""
    c = pd.read_parquet(path)
    c = c.copy()
    c["observation_time"] = pd.to_datetime(c["observation_time"], utc=True)
    w = c[(c["observation_time"] >= WINDOW_START)
          & (c["observation_time"] <= WINDOW_END)].copy()
    return w.sort_values("observation_time").reset_index(drop=True)


def pick_analysis(record: dict) -> dict | None:
    """The one cmeAnalyses entry that speaks for this record (DEC-041(b))."""
    an = record.get("cmeAnalyses") or []
    if not an:
        return None
    for a in an:
        if a.get("isMostAccurate"):
            return a
    return an[0]


def load_donki(cme_dir: Path) -> pd.DataFrame:
    """Flatten every acquired DONKI CME record into one row per record.

    Records are never dropped: one with no analysis still exists as an event
    (its speed/halfAngle are NaN) so coverage counts stay honest.
    """
    rows = []
    for f in sorted(Path(cme_dir).glob("*.json")):
        with open(f, encoding="utf-8") as fh:
            records = json.load(fh)
        for r in records:
            a = pick_analysis(r) or {}
            rows.append({
                "activityID": r.get("activityID", ""),
                "start_time": pd.to_datetime(r.get("startTime"), utc=True,
                                             errors="coerce"),
                "speed": a.get("speed"),
                "half_angle": a.get("halfAngle"),
                "type": a.get("type"),
                "source_file": f.name,
            })
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    d = d.dropna(subset=["start_time"])
    w = d[(d["start_time"] >= WINDOW_START)
          & (d["start_time"] <= WINDOW_END)].copy()
    return w.sort_values("start_time").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# matching (DEC-041(c))
# --------------------------------------------------------------------------------------

def candidate_pairs(cdaw_t: np.ndarray, donki_t: np.ndarray,
                    tol_h: float) -> pd.DataFrame:
    """All pairs within tol_h, as (i, j, dt_hours) with dt = cdaw - donki."""
    order_c = np.argsort(cdaw_t)
    ct = cdaw_t[order_c]
    tol = np.timedelta64(int(tol_h * 3600), "s")
    ii, jj, dd = [], [], []
    for j, t in enumerate(donki_t):
        lo = np.searchsorted(ct, t - tol, side="left")
        hi = np.searchsorted(ct, t + tol, side="right")
        for k in range(lo, hi):
            i = order_c[k]
            dt = (cdaw_t[i] - t) / np.timedelta64(3600, "s")
            ii.append(int(i))
            jj.append(int(j))
            dd.append(float(dt))
    p = pd.DataFrame({"cdaw_i": ii, "donki_j": jj, "dt_h": dd})
    if p.empty:
        return p
    # closest pair first (primary key |dt_h|); ties broken deterministically by
    # (cdaw_i, donki_j) so the result never depends on input row order
    p["_abs"] = p["dt_h"].abs()
    p = p.sort_values(["_abs", "cdaw_i", "donki_j"],
                      kind="mergesort").drop(columns="_abs")
    return p.reset_index(drop=True)


def greedy_match(cdaw: pd.DataFrame, donki: pd.DataFrame,
                 tol_h: float = PRIMARY_TOL_H) -> pd.DataFrame:
    """One-to-one greedy matching, closest pair first (DEC-041(c)).

    Ties in |dt| are broken by the catalogues' own IDs (activityID, then
    cme_id) as pre-registered -- never by row order, so feeding the same
    catalogue in a different order yields the same pairs.
    """
    ct = cdaw["observation_time"].to_numpy()
    dt = donki["start_time"].to_numpy()
    pairs = candidate_pairs(ct, dt, tol_h)
    if pairs.empty:
        return pd.DataFrame(columns=["cdaw_id", "donki_id", "dt_h"])
    pairs["cdaw_id"] = cdaw["cme_id"].to_numpy()[pairs["cdaw_i"].astype(int)]
    pairs["donki_id"] = donki["activityID"].to_numpy()[pairs["donki_j"].astype(int)]
    pairs["_abs"] = pairs["dt_h"].abs()
    pairs = pairs.sort_values(["_abs", "cdaw_id", "donki_id"],
                              kind="mergesort").drop(columns="_abs")
    used_c: set[int] = set()
    used_d: set[int] = set()
    keep = []
    for row in pairs.itertuples(index=False):
        if row.cdaw_i in used_c or row.donki_j in used_d:
            continue
        used_c.add(row.cdaw_i)
        used_d.add(row.donki_j)
        keep.append(row)
    if not keep:
        return pd.DataFrame(columns=["cdaw_id", "donki_id", "dt_h"])
    m = pd.DataFrame(keep)
    ci = m["cdaw_i"].astype(int).to_numpy()
    dj = m["donki_j"].astype(int).to_numpy()
    out = pd.DataFrame({
        "cdaw_i": ci,
        "cdaw_id": cdaw["cme_id"].to_numpy()[ci],
        "donki_j": dj,
        "donki_id": donki["activityID"].to_numpy()[dj],
        "dt_h": m["dt_h"].astype(float).to_numpy(),
        "cdaw_time": cdaw["observation_time"].to_numpy()[ci],
        "donki_time": donki["start_time"].to_numpy()[dj],
        "cdaw_speed": cdaw["linear_speed_kms"].to_numpy()[ci],
        "donki_speed": donki["speed"].to_numpy()[dj],
        "cdaw_is_halo": cdaw["is_halo"].to_numpy()[ci],
        "cdaw_width_deg": cdaw["width_deg"].to_numpy()[ci],
        "donki_half_angle": donki["half_angle"].to_numpy()[dj],
        "donki_type": donki["type"].to_numpy()[dj],
    })
    return out.sort_values("dt_h", kind="mergesort").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# metrics (DEC-041(e))
# --------------------------------------------------------------------------------------

def cohen_kappa(tp: int, fp: int, fn: int, tn: int) -> float:
    n = tp + fp + fn + tn
    if n == 0:
        return float("nan")
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    if pe == 1.0:
        return float("nan")
    return (po - pe) / (1.0 - pe)


def halo_table(matched: pd.DataFrame, half_angle_min: float) -> dict:
    """2x2 of CDAW is_halo vs DONKI halfAngle >= threshold, plus kappa."""
    m = matched.dropna(subset=["cdaw_is_halo", "donki_half_angle"])
    if m.empty:
        return {"n": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0,
                "agreement": float("nan"), "kappa": float("nan")}
    a = m["cdaw_is_halo"].astype(bool).to_numpy()
    b = (m["donki_half_angle"].astype(float) >= half_angle_min).to_numpy()
    tp = int(np.sum(a & b))
    fp = int(np.sum(~a & b))
    fn = int(np.sum(a & ~b))
    tn = int(np.sum(~a & ~b))
    n = tp + fp + fn + tn
    return {"n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "agreement": (tp + tn) / n if n else float("nan"),
            "kappa": cohen_kappa(tp, fp, fn, tn)}


def speed_agreement(matched: pd.DataFrame) -> dict:
    """Speed agreement against CDAW linear speed (DEC-041(e))."""
    m = matched.dropna(subset=["cdaw_speed", "donki_speed"])
    m = m[(m["cdaw_speed"] > 0) & (m["donki_speed"] > 0)]
    if m.empty:
        return {"n": 0}
    v_c = m["cdaw_speed"].to_numpy(dtype=float)
    v_d = m["donki_speed"].to_numpy(dtype=float)
    absd = np.abs(v_d - v_c)
    rel = absd / v_c
    rho = float(pd.Series(v_c).corr(pd.Series(v_d), method="spearman"))
    return {"n": int(len(m)),
            "median_abs_diff_kms": float(np.median(absd)),
            "median_rel_diff": float(np.median(rel)),
            "spearman_rho": rho,
            "frac_within_20pct": float(np.mean(rel <= 0.20)),
            "median_cdaw_speed": float(np.median(v_c)),
            "median_donki_speed": float(np.median(v_d))}


def annual_coverage(cdaw: pd.DataFrame, donki: pd.DataFrame,
                    matched: pd.DataFrame) -> pd.DataFrame:
    cy = cdaw.assign(year=cdaw["observation_time"].dt.year)
    dy = donki.assign(year=donki["start_time"].dt.year)
    my = matched.assign(
        year=pd.to_datetime(matched["cdaw_time"]).dt.year)
    tab = pd.DataFrame({"year": range(int(WINDOW_START.year),
                                      int(WINDOW_END.year) + 1)})
    tab = tab.merge(cy.groupby("year").size().rename("cdaw"), on="year",
                    how="left")
    tab = tab.merge(dy.groupby("year").size().rename("donki"), on="year",
                    how="left")
    tab = tab.merge(my.groupby("year").size().rename("matched"), on="year",
                    how="left")
    return tab.fillna(0).astype({"cdaw": int, "donki": int, "matched": int})


def summary(cdaw: pd.DataFrame, donki: pd.DataFrame,
            matched: pd.DataFrame, tol_h: float = PRIMARY_TOL_H) -> dict:
    """Everything crosscheck.json reports, from the artefacts on disk."""
    n_c, n_d, n_m = len(cdaw), len(donki), len(matched)
    union = n_c + n_d - n_m
    dt = matched["dt_h"].abs() if len(matched) else pd.Series(dtype=float)
    halo = {f"half_angle_{int(a)}": halo_table(matched, a) for a in HALO_ANGLES}
    sens = []
    for tol in SENSITIVITY_TOL_H:
        m2 = greedy_match(cdaw, donki, tol)
        sens.append({"tol_h": tol, "matched": int(len(m2)),
                     "cdaw_coverage": float(len(m2) / n_c) if n_c else float("nan"),
                     "donki_coverage": float(len(m2) / n_d) if n_d else float("nan")})
    return {
        "design": {
            "decision": "DEC-041",
            "window_start": str(WINDOW_START.date()),
            "window_end": str(WINDOW_END.date()),
            "primary_tolerance_h": tol_h,
            "halo_thresholds_deg": list(HALO_ANGLES),
        },
        "counts": {"cdaw": n_c, "donki": n_d, "matched": n_m,
                   "cdaw_only": n_c - n_m, "donki_only": n_d - n_m,
                   "jaccard": float(n_m / union) if union else float("nan")},
        "dt_hours": ({"median": float(dt.median()),
                       "p90": float(dt.quantile(0.90)),
                       "max": float(dt.max())} if len(dt) else
                      {"median": float("nan"), "p90": float("nan"),
                       "max": float("nan")}),
        "speed": speed_agreement(matched),
        "halo": halo,
        "sensitivity": sens,
    }
