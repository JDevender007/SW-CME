"""Stage 28 — which causal feature family carries the Vsw skill? (DEC-035).

Leave-one-family-out ablation with a fixed learner (LightGBM, residual target) across all
five horizons and three seeds. Nothing is selected on the test split: every arm at every
horizon is reported. See `src/vssc_sw/v2/ablation.py` for the design and the caveat about
overlapping information between families.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import ablation as A  # noqa: E402
from vssc_sw.v2.dataset import build_all  # noqa: E402


def main():
    P = paths()
    exp = P["results"] / "exp_15_feature_ablation"
    print("=" * 70, flush=True)
    print("STAGE 28 - feature-family ablation (Vsw)", flush=True)
    print("=" * 70, flush=True)

    reg = pd.read_csv(P["project_root"] / "MODEL_INPUT_FEATURES.csv")
    ds = build_all(horizons=list(A.HORIZONS), save=False, verbose=False)
    fam = A.family_map(reg)
    n_expected = sum(len(v) for v in fam.values())
    print(f"[ablation] {len(ds['feature_cols'])} features "
          f"({n_expected} in the four families, {len(ds['feature_cols']) - n_expected} "
          f"outside)", flush=True)

    tab, summary = A.run_ablation(ds["splits"], ds["feature_cols"], fam)
    A.save(tab, summary, exp)

    for split in ("val", "test"):
        print(f"[ablation] --- {split} ---", flush=True)
        for rec in summary[f"seeds_significant_{split}"]:
            print(f"[ablation] Vsw +{rec['horizon_h']:>2}h remove {rec['family_removed']:13s} "
                  f"dMAE {rec['delta_mean']:+.3f} "
                  f"[{rec['delta_min']:+.3f}, {rec['delta_max']:+.3f}] "
                  f"sig {rec['n_significant']}/{rec['n_seeds']}", flush=True)
    used = [r for r in summary["seeds_significant_test"] if r["significant_all_seeds"]]
    harmful = [r for r in summary["seeds_significant_test"] if r["harmful_all_seeds"]]
    print(f"[ablation] helpful at all seeds (test): {len(used)} of "
          f"{len(summary['seeds_significant_test'])} cells; harmful: {len(harmful)}",
          flush=True)
    for r in used:
        print(f"[ablation]   helpful: {r['family_removed']} +{r['horizon_h']}h "
              f"{r['delta_mean']:+.3f} km/s", flush=True)
    for r in harmful:
        print(f"[ablation]   harmful: {r['family_removed']} +{r['horizon_h']}h "
              f"{r['delta_mean']:+.3f} km/s", flush=True)
    print(f"[ablation] max |seed spread| test {summary['max_abs_seed_spread_test']:.3f} / "
          f"val {summary['max_abs_seed_spread_val']:.3f} km/s", flush=True)
    print("STAGE 28 OK", flush=True)


if __name__ == "__main__":
    main()
