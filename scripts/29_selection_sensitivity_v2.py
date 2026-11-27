"""Stage 29 — how decisive was the validation-based model choice? (DEC-036).

Re-ranks the six stage-14 candidates by validation MAE, takes the runner-up, and compares
the two on the test split on their common rows with a paired moving-block bootstrap.

This is a **diagnostic of selection risk**, not a re-selection: no model is re-chosen, and
the headline numbers of stage 14 do not change. It exists because "selected on validation
only" is only half a claim — the other half is whether the choice mattered.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2 import selection as S  # noqa: E402


def main():
    P = paths()
    out = P["results"] / "exp_16_selection_sensitivity"
    print("=" * 70, flush=True)
    print("STAGE 29 - model-choice sensitivity", flush=True)
    print("=" * 70, flush=True)

    tree = P["results"] / "exp_03_trees" / "tree_models.csv"
    d = S.load_candidates(tree)
    tab, summary = S.run(d, P["predictions"] / "v2")
    S.save(tab, summary, out)

    print(f"[select] {summary['n_tasks']} tasks, 6 candidates each, "
          f"exactly one selected model per task", flush=True)
    for _, r in tab.iterrows():
        verdict = "decisive " if r["decisive"] else "NOT-decisive"
        print(f"[select] {r['param']:18s} +{int(r['horizon_h']):>2}h  "
              f"sel {r['selected_model']:16s} vs {str(r['runner_up_model']):16s}  "
              f"dMAE {r['delta_mae']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  "
              f"{verdict}  (val rank {int(r['selected_val_rank_common'])}/"
              f"{int(r['n_candidates'])}, test rank "
              f"{int(r['selected_test_rank_common'])}/{int(r['n_candidates'])})",
              flush=True)
        if r["fair_val_winner"] != r["selected_model"]:
            print(f"[select]   NOTE: fair-row validation ranking would have chosen "
                  f"{r['fair_val_winner']} instead of {r['selected_model']} "
                  f"at +{int(r['horizon_h'])} h ({r['param']})", flush=True)
    print(f"[select] decisive {summary['n_decisive']}/{summary['n_tasks']}, "
          f"selection was test-best on shared rows in "
          f"{summary['n_selected_is_test_best_common']}/{summary['n_tasks']}, "
          f"mean |dMAE| {summary['mean_abs_delta_mae']:.3f}", flush=True)
    print(f"[select] fair-row ranking changed the validation winner in "
          f"{summary['n_val_ranking_changed_by_fair_rows']} of "
          f"{summary['n_tasks']} tasks", flush=True)
    wt = summary["worst_task"]
    if wt is not None:
        print(f"[select] worst cost of the choice "
              f"{summary['max_cost_of_selection']:+.3f} "
              f"({wt['param']} +{wt['horizon_h']} h), "
              f"largest benefit {summary['max_benefit_of_selection']:+.3f}", flush=True)
    mx = summary["max_selection_effect_vs_margin"]
    if mx is not None:
        print(f"[select] selection effect vs the margin over persistence: worst "
              f"{mx:.3f}x of the margin, "
              f"flips the beats-persistence conclusion in "
              f"{summary['n_selection_flips_beats_persistence']} of "
              f"{summary['n_tasks']} tasks", flush=True)
    print("STAGE 29 OK", flush=True)


if __name__ == "__main__":
    main()
