"""Single reproduce command for the ISW-CME v2 pipeline.

    python scripts/run_all_v2.py             # full run
    python scripts/run_all_v2.py --from 14   # resume at stage 14
    python scripts/run_all_v2.py --only 18b  # one stage (labels, not numbers)

Each stage is a separate process so a failure leaves the earlier artefacts intact.

Stages 22–29 run **before** 20–21: the figures and the reports consume their output.
20–21, the stage-27 ledger check and the stage-30 completion report have to come last
(stage 30 attests every artefact, including the ledger verdict from 27).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# (stage number, log label, script) **in execution order**. `--from` resumes at that
# stage in this order (so `--from 20` runs only the figures and reports, and resuming
# after a failed 24 still regenerates them); `--only` matches the label (`--only 18b`).
STAGES = [
    (12, "12", "12_build_dataset_v2.py"),
    (13, "13", "13_baselines_v2.py"),
    (14, "14", "14_train_trees_v2.py"),
    (15, "15", "15_cme_occurrence.py"),
    (16, "16", "16_cme_parameters.py"),
    (17, "17", "17_uncertainty_v2.py"),
    (18, "18", "18_aia_gate.py"),
    (18.5, "18b", "18b_aia_seed_robustness.py"),
    (19, "19", "19_geomag_ablation.py"),
    # stage 46 builds the coronagraph feature table that stage 22 consumes, so it
    # runs first even though its number is higher (DEC-072)
    (46, "46", "46_coronagraph_features.py"),
    (22, "22", "22_cme_arrival_v2.py"),
    (23, "23", "23_cme_aware_v2.py"),
    (24, "24", "24_seed_robustness_v2.py"),
    (25, "25", "25_extreme_events_v2.py"),
    (26, "26", "26_artefact_manifest.py"),
    (28, "28", "28_feature_ablation_v2.py"),
    (29, "29", "29_selection_sensitivity_v2.py"),
    (31, "31", "31_cdaw_donki_crosscheck.py"),
    (32, "32", "32_deep_models_v2.py"),
    (33, "33", "33_accuracy_ceiling.py"),
    (34, "34", "34_aia_image_models.py"),
    (35, "35", "35_aia_cadence.py"),
    (36, "36", "36_aia_window.py"),
    (37, "37", "37_aia_resolution.py"),
    (38, "38", "38_aia_association.py"),
    (39, "39", "39_aia_launch.py"),
    (40, "40", "40_aia_content.py"),
    (41, "41", "41_aia_capacity.py"),
    (42, "42", "42_aia_fov.py"),
    (43, "43", "43_aia_channels.py"),
    (44, "44", "44_earth_directed.py"),
    (45, "45", "45_cnn_lstm.py"),
    # stage 47 is the thin multimodal experiment (DEC-073); it reads the daily AIA
    # cache and the core dataset, so it runs after the deep comparison and before
    # the figures that render its table
    (47, "47", "47_multimodal_thin.py"),
    # stage 48 builds the two optional outputs (DEC-075); it reloads the stage-22
    # arrival model, so it runs after 22 and after 47, before the reports
    (48, "48", "48_optional_outputs.py"),
    # stage 49 is the optional rate-of-change experiment (DEC-078, W-06); it reads
    # the stage-12 splits only, so it runs after 48 and before the reports
    (49, "49", "49_rate_of_change.py"),
    # stage 50 is the capacity probe (DEC-080); it reads the stage-12 splits only,
    # so it runs after 49 and before the reports that render it
    (50, "50", "50_capacity_probe.py"),
    # stage 51 is the validation-only unreachable-cells attempt (DEC-082); like
    # 49/50 it reads the stage-12 splits only, so it runs before the reports
    (51, "51", "51_unreachable_attempt.py"),
    # stage 52 is the multimodal ablation completion (DEC-085); like 49-51 it
    # reads stage-12 splits + caches only, so it runs before the reports
    (52, "52", "52_multimodal_ablations.py"),
    # stage 53 evaluates the frozen stage-22 coronagraph arm on the DEC-088
    # coverage (DEC-089); reads stage-46 features + exp_10 models only
    (53, "53", "53_coronagraph_coverage_eval.py"),
    # stage 54 extracts STEREO features + evaluates the first STEREO arm (DEC-093)
    (54, "54", "54_stereo_arm.py"),
    # stage 55 is the windowed STEREO arm completing item 4 (DEC-095)
    (55, "55", "55_stereo_windowed.py"),
    # stages 56-59: C3 arm (DEC-097), STEREO +48h/B arms (DEC-098), drag model
    # (DEC-099) and the explainability polish (DEC-100) - all read only frozen
    # splits/caches/models, so they run after 55 and before the reports
    (56, "56", "56_c3_arm.py"),
    (57, "57", "57_stereo_w48.py"),
    (58, "58", "58_drag_model.py"),
    (59, "59", "59_explainability_probe.py"),
    # stages 60-61 complete the remaining-work items 2-3 (DEC-104/105)
    (60, "60", "60_c3_only_arm.py"),
    (61, "61", "61_stereo_w48.py"),
    # stage 62 is the ambient-profile drag variant completing item 5 (DEC-107)
    (62, "62", "62_drag_profile.py"),
    # stage 63 completes the STEREO window grid at +72h (DEC-111)
    (63, "63", "63_stereo_w72.py"),
    # stage 64 is the bounded accuracy-improvement probe (DEC-114); like 49-63 it
    # reads only frozen splits/predictions, so it runs after 63 and before the reports
    (64, "64", "64_improvement_probe.py"),
    (20, "20", "20_figures_v2.py"),
    (21, "21", "21_reports_v2.py"),
    (27, "27", "27_verify_claims.py"),
    (30, "30", "30_completion_report_v2.py"),
]


def _start_index(start: str):
    """Index in STAGES of the first stage to run; `len(STAGES)` means 'past the end'."""
    s = str(start).strip()
    for i, (num, label, _) in enumerate(STAGES):
        if label == s or f"{num:g}" == s:
            return i
    try:
        v = float(s)
    except ValueError:
        return None
    return len(STAGES) if v > max(n for n, _, _ in STAGES) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="12",
                    help="resume at this stage in execution order (number or label)")
    ap.add_argument("--only", nargs="*", default=None,
                    help="stage labels, e.g. --only 18b 20 21")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the stage plan in execution order, run nothing")
    args = ap.parse_args()

    i0 = _start_index(args.start)
    if i0 is None:
        ap.error(f"--from {args.start} is not a stage; valid stages: "
                 + ", ".join(lab for _, lab, _ in STAGES))

    log_dir = ROOT / "results" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    only = set(args.only) if args.only else None
    todo = [s for s in STAGES[i0:]
            if only is None or s[1] in only or f"{s[0]:g}" in only]
    if not todo:
        print("nothing to do")
        return 0
    if args.dry_run:
        for _, label, script in todo:
            print(f"[plan] {label:>3}  scripts/{script}")
        return 0
    for _, label, script in todo:
        t0 = time.time()
        log = log_dir / f"stage{label}.log"
        print(f"[run_all] stage {label} -> {log.name}", flush=True)
        with open(log, "w", encoding="utf-8") as f:
            proc = subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / script)],
                                  stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        print(f"[run_all] stage {label} exit={proc.returncode} in {time.time() - t0:.1f}s",
              flush=True)
        if proc.returncode != 0:
            print(f"[run_all] FAILED at stage {label}; see {log}", flush=True)
            return proc.returncode
    print("[run_all] all stages OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
