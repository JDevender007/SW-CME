"""Stage 31 - CDAW <-> DONKI catalogue cross-check (DEC-041).

The comparison is fully pre-registered in DEC-041 (window, analysis selection,
matching rule, tolerances, categories, metrics); this stage only executes it
against the acquired catalogues and writes the artefacts that stage 21 renders
into claim-ledger rows. Nothing here decides a rule after seeing an outcome.

Artefacts:
  results/exp_18_cdaw_donki/crosscheck.json   design + every headline number
  results/exp_18_cdaw_donki/matched_pairs.csv every matched pair (both IDs)
  results/exp_18_cdaw_donki/annual_coverage.csv  per-year counts, both catalogues
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import crosscheck as X  # noqa: E402


def main() -> int:
    P = paths()
    out = P["results"] / "exp_18_cdaw_donki"
    out.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print("STAGE 31 - CDAW <-> DONKI catalogue cross-check (DEC-041)", flush=True)
    print("=" * 70, flush=True)

    cdaw_path = P["cme_dir"] / "cme_catalog.parquet"
    donki_dir = P["donki_dir"] / "CME"
    cdaw = X.load_cdaw(cdaw_path)
    donki = X.load_donki(donki_dir)
    print(f"[31] CDAW in window: {len(cdaw):,}   DONKI in window: {len(donki):,}",
          flush=True)
    if cdaw.empty or donki.empty:
        print(f"[31] ABORT: empty input (cdaw={len(cdaw)}, donki={len(donki)}); "
              f"check {cdaw_path} and {donki_dir}", flush=True)
        return 1

    matched = X.greedy_match(cdaw, donki, X.PRIMARY_TOL_H)
    print(f"[31] matched at +/-{X.PRIMARY_TOL_H:g} h: {len(matched):,} "
          f"(cdaw_only {len(cdaw) - len(matched):,}, "
          f"donki_only {len(donki) - len(matched):,})", flush=True)

    summary = X.summary(cdaw, donki, matched, X.PRIMARY_TOL_H)
    with open(out / "crosscheck.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # every matched pair, with both catalogues' own IDs: the overlap claim is
    # auditable row by row, not just as a count
    keep_cols = ["cdaw_id", "donki_id", "dt_h", "cdaw_time", "donki_time",
                 "cdaw_speed", "donki_speed", "cdaw_is_halo", "cdaw_width_deg",
                 "donki_half_angle", "donki_type"]
    m = matched[keep_cols].copy() if len(matched) else pd.DataFrame(columns=keep_cols)
    m.to_csv(out / "matched_pairs.csv", index=False)

    annual = X.annual_coverage(cdaw, donki, matched)
    annual.to_csv(out / "annual_coverage.csv", index=False)

    sp = summary["speed"]
    print(f"[31] speed: n={sp.get('n', 0):,} "
          f"median |dv| {sp.get('median_abs_diff_kms', float('nan')):.1f} km/s, "
          f"rho {sp.get('spearman_rho', float('nan')):.3f}, "
          f"within 20% {100 * sp.get('frac_within_20pct', float('nan')):.1f}%",
          flush=True)
    for k, v in summary["halo"].items():
        print(f"[31] halo {k}: n={v['n']:,} agreement {v['agreement']:.3f} "
              f"kappa {v['kappa']:.3f}", flush=True)
    print(f"[31] jaccard {summary['counts']['jaccard']:.3f}; "
          f"sensitivity: " + ", ".join(
              f"+/-{s['tol_h']:g} h -> {s['matched']:,}"
              for s in summary["sensitivity"]), flush=True)
    print(f"[31] wrote {out}", flush=True)
    print("STAGE 31 OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
