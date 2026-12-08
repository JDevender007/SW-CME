"""Stage 45 - CNN-LSTM as the fifth deep architecture (DEC-069).

The experiment itself is stage 32's own grid re-run through stage 32's own
harness: ``Stage.ensure_fit`` keys every fit by architecture, so the 152 fits
that already exist are re-read rather than retrained and only the CNN-LSTM
candidates are new. This stage therefore delegates to ``32_deep_models_v2.main()``
(one code path, one cache) and then writes the isolated artefact DEC-069
pre-registers: what the new family scores, where it ranks, how many tasks it
wins, and whether adding it would have changed any selection - the
counterfactual being computed from the **validation** records only, because
re-reading the test block of an architecture that lost selection would be a
second look at test data.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402

LEGACY_ARCHS = ("gru", "lstm", "tcn", "transformer")
NEW_ARCH = "cnn_lstm"


def _load_stage32():
    """Import ``scripts/32_deep_models_v2.py`` as a module (same package-less style)."""
    spec = importlib.util.spec_from_file_location(
        "vssc_stage32", ROOT / "scripts" / "32_deep_models_v2.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load scripts/32_deep_models_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rank(val: float, all_scores: dict) -> int:
    """1 = best. Ties broken by the number of strictly better scores."""
    return 1 + sum(1 for v in all_scores.values() if v < val)


def counterfactual(all_scores: dict, legacy=LEGACY_ARCHS) -> dict:
    """Best legacy architecture for one task, from the same validation records."""
    cand = {a: v for a, v in all_scores.items() if a in legacy}
    best = min(cand, key=cand.get)
    return {"arch": best, "val_mae": cand[best]}


def score_block(selections: dict) -> tuple[list[dict], dict]:
    """Per-task rows + counts for one selection map (base or multimodal)."""
    rows, n_wins, n_changed = [], 0, 0
    for key in sorted(selections):
        s = selections[key]
        all_scores = s["all"]
        if NEW_ARCH not in all_scores:
            continue
        cf = counterfactual(all_scores)
        rank = _rank(all_scores[NEW_ARCH], all_scores)
        changed = s["arch"] != cf["arch"]
        n_wins += int(s["arch"] == NEW_ARCH)
        n_changed += int(changed)
        rows.append({
            "task": key,
            "selected_5arch": s["arch"],
            "selected_4arch": cf["arch"],
            "selection_changed": changed,
            "cnn_lstm_val_mae": all_scores[NEW_ARCH],
            "cnn_lstm_rank_of_5": rank,
            "best_val_mae": s["val_mae"],
            "val_mae_all": {a: all_scores[a] for a in sorted(all_scores)},
        })
    return rows, {"tasks": len(rows), "cnn_lstm_selected": n_wins,
                  "selections_changed": n_changed}


def _table(rows: list[dict], test_mae: dict) -> str:
    head = ("| Task | Selected (5 archs) | Selected (4 archs, counterfactual) "
            "| Changed | CNN-LSTM val MAE | Rank | CNN-LSTM test MAE |")
    lines = [head, "|---|---|---|---|---|---|---|"]
    for r in rows:
        tm = test_mae.get(r["task"])
        tm_txt = f"{tm:.4f}" if tm is not None else "n/a"
        changed = "yes" if r["selection_changed"] else "no"
        lines.append(
            f"| {r['task']} | {r['selected_5arch']} | {r['selected_4arch']} | "
            f"{changed} | {r['cnn_lstm_val_mae']:.4f} | "
            f"{r['cnn_lstm_rank_of_5']}/5 | {tm_txt} |")
    return "\n".join(lines)


def markdown(res: dict) -> str:
    b, m = res["base_rows"], res["multimodal_rows"]
    lines = [
        "## CNN-LSTM in the deep comparison (stage 45, DEC-069)", "",
        f"Artefact: `results/exp_32_cnn_lstm/cnn_lstm.json`. The comparison is the "
        f"stage-32 grid re-run with `ARCHS` extended to five families. The grid "
        f"holds {res['counts']['fits_grid']} fits, "
        f"{res['counts']['fits_cnn_lstm']} of them CNN-LSTM: a cold run trains the "
        f"candidates that are missing and a warm run re-reads every fit from cache, "
        f"so the numbers below do not depend on which. Selection is unchanged: "
        f"validation MAE, test scored once per fit and never used to choose "
        f"anything.", "",
        "### Base arm (20 tasks, seed 42)", "",
        _table(b, res["test_mae_base"]), "",
        f"CNN-LSTM is selected in {res['counts']['base']['cnn_lstm_selected']} of "
        f"{res['counts']['base']['tasks']} base tasks; adding it would have changed "
        f"the selection in "
        f"{res['counts']['base']['selections_changed']} of them against the "
        f"four-arch counterfactual.", "",
        "### Multimodal arm (5 Vsw horizons, seed 42)", "",
        _table(m, res["test_mae_mm"]), "",
        f"CNN-LSTM is selected in {res['counts']['mm']['cnn_lstm_selected']} of "
        f"{res['counts']['mm']['tasks']} multimodal horizons; selections changed in "
        f"{res['counts']['mm']['selections_changed']}.", "",
        "The counterfactual column is validation-only by construction: it is what "
        "the selection would have been with four candidates, computed from the same "
        "fit records. Test metrics appear only as recorded per fit, and the "
        "authoritative deep-versus-tree claim is the one stage 32 recomputed under "
        "the five-architecture selection (`results/exp_19_deep/deep_summary.json`).",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    P = paths()
    exp = P["results"] / "exp_32_cnn_lstm"
    exp.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print("STAGE 45 - CNN-LSTM, the fifth deep architecture (DEC-069)", flush=True)
    print("=" * 70, flush=True)

    from vssc_sw.v2 import deep as D
    if NEW_ARCH not in D.ARCHS:
        raise RuntimeError(f"{NEW_ARCH} missing from deep.ARCHS")

    fits_before = len(list((P["results"] / "exp_19_deep" / "fits").glob("*.json")))

    # one code path: stage 32 re-run with the extended architecture list
    st32 = _load_stage32()
    rc = st32.main()
    if rc != 0:
        return rc

    fits_after = len(list((P["results"] / "exp_19_deep" / "fits").glob("*.json")))
    with open(P["results"] / "exp_19_deep" / "deep_summary.json",
              encoding="utf-8") as f:
        summary = json.load(f)

    base_rows, base_counts = score_block(summary["selections"])
    mm_rows, mm_counts = score_block(summary["multimodal_selections"])

    # per-fit test metrics as stage 32 recorded them (never a selection surface)
    import pandas as pd
    tab = pd.read_csv(P["results"] / "exp_19_deep" / "deep_results.csv")
    cnn = tab[(tab["arch"] == NEW_ARCH) & (tab["seed"] == 42)]
    test_base = {(f"{r['param']}_{int(r['horizon_h'])}h"): float(r["test_MAE"])
                 for _, r in cnn[cnn["arm"] == "base"].iterrows()}
    test_mm = {f"{int(r['horizon_h'])}h": float(r["test_MAE"])
               for _, r in cnn[cnn["arm"] == "mm"].iterrows()}

    res = {
        "stage": 45,
        "decision": "DEC-069",
        "runs": "scripts/32_deep_models_v2.py re-run through its own harness "
                "(cached fits re-read; only new candidates trained)",
        "design": summary["design"],
        "counts": {
            # run-invariant (DEC-071): what the grid holds, not what this run did
            "fits_grid": int(len(tab)),
            "fits_cnn_lstm": int((tab["arch"] == NEW_ARCH).sum()),
            # run metadata: a cold run trains, a warm run re-reads (never a result)
            "fits_trained_this_run": fits_after - fits_before,
            "fits_reused_this_run": fits_before,
            "base": base_counts,
            "mm": mm_counts,
            "deep_beats_tree": summary["counts"].get("deep_beats_tree"),
            "multimodal_better": summary["counts"].get("multimodal_better"),
        },
        "base_rows": base_rows,
        "multimodal_rows": mm_rows,
        "test_mae_base": test_base,
        "test_mae_mm": test_mm,
        "protocol": "selection by validation MAE only; test scored once per fit "
                    "and never used to choose; counterfactual is validation-only",
        "artefacts": {
            "deep_summary": "results/exp_19_deep/deep_summary.json",
            "deep_results": "results/exp_19_deep/deep_results.csv",
        },
    }

    out = exp / "cnn_lstm.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, allow_nan=False)
    (exp / "cnn_lstm.md").write_text(markdown(res), encoding="utf-8")

    c = res["counts"]
    print(f"[45] fits {fits_before} -> {fits_after} "
          f"(+{c['fits_trained_this_run']} trained this run, "
          f"{c['fits_reused_this_run']} reused)", flush=True)
    print(f"[45] base: cnn_lstm selected in {c['base']['cnn_lstm_selected']}/"
          f"{c['base']['tasks']}, selections changed "
          f"{c['base']['selections_changed']}", flush=True)
    print(f"[45] multimodal: cnn_lstm selected in {c['mm']['cnn_lstm_selected']}/"
          f"{c['mm']['tasks']}, selections changed "
          f"{c['mm']['selections_changed']}", flush=True)
    print(f"[45] deep beats tree in {c['deep_beats_tree']}/20 tasks", flush=True)
    print(f"[45] wrote {out}", flush=True)
    print("STAGE 45 OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
