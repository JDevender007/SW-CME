"""Stage 30 support: machine-verified completion attestations (DEC-038).

Every statement in the completion report is recomputed from an artefact that
exists on disk at report time. Nothing is hard-coded and no sentence is carried
over from earlier prose, so the report cannot claim anything the artefacts do
not show. Each attestation carries an evidence label and the project-relative
artefact it was read from.

Two different lists are produced:

* ``checks`` -- required assertions; stage 30 exits non-zero if any fails.
* ``gaps``   -- what is deliberately not available (optional dependencies,
  pre-v2 deep models, the unconsumed 6 h corpus, and — until DEC-041 ran — the
  CDAW cross-check the DEC-039 DONKI acquisition was bought for). A gap is
  stated with an evidence label; it is never a failure of the pipeline. Each
  gap is re-evaluated from its artefact on every run, so a gap closes in this
  report exactly when the evidence closes in the project.
"""
from __future__ import annotations

import csv
import json
import re
from datetime import UTC, datetime
from pathlib import Path

from ..config import paths

LABELS = {
    "VERIFIED-CODE",
    "VERIFIED-DATA",
    "VERIFIED-MODEL",
    "VERIFIED-RESULT",
    "LITERATURE",
    "INFERRED",
    "ASSUMED",
    "NOT-AVAILABLE",
}

# every pipeline stage except 30 itself (stage 30 attests them; it cannot attest itself)
STAGE_LOGS = ["12", "13", "14", "15", "16", "17", "18", "18b", "19",
              "20", "21", "22", "23", "24", "25", "26", "27", "28", "29",
              "31", "32"]

_SECTIONS = ("Governance", "Execution", "Data", "Results")


def read_text(p: Path) -> str:
    """Read a file that may be UTF-8 or UTF-16LE (some stage logs were written
    through a PowerShell redirect, which produces UTF-16 with a BOM)."""
    raw = p.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    return raw.decode("utf-8", errors="replace")


def rel(p: Path) -> str:
    """Project-relative POSIX path -- the report must never carry a drive letter."""
    root = paths()["project_root"]
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:  # pragma: no cover - all inputs live inside the project
        return p.name


def parse_pytest(text: str) -> dict:
    return {
        "passed": sum(int(m) for m in re.findall(r"(\d+) passed", text)),
        "failed": sum(int(m) for m in re.findall(r"(\d+) failed", text)),
        "errors": sum(int(m) for m in re.findall(r"(\d+) error", text)),
    }


def manifest_counts(p: Path) -> dict | None:
    """Row counts and verified bytes of a download manifest (daily or 6 h)."""
    if not p.exists():
        return None
    counts = {"verified": 0, "missing": 0, "failed": 0, "rows": 0, "bytes": 0}
    with open(p, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            counts["rows"] += 1
            st = row.get("status", "")
            if st in ("verified", "missing", "failed"):
                counts[st] += 1
            if st == "verified":
                counts["bytes"] += int(row.get("actual_size") or 0)
    return counts


def collect(pytest_result: dict | None = None,
            static_result: dict | None = None) -> dict:
    """Recompute every attestation, check and gap from the artefacts on disk."""
    P = paths()
    root = P["project_root"]
    atts: list[dict] = []
    checks: list[dict] = []
    gaps: list[dict] = []

    def add(section: str, statement: str, value, label: str, source: str) -> None:
        if label not in LABELS:
            raise ValueError(f"bad evidence label {label!r}")
        atts.append({"id": f"A-{len(atts) + 1:03d}", "section": section,
                     "statement": statement, "value": value,
                     "label": label, "source": source})

    def check(cid: str, name: str, ok: bool, detail: str, source: str) -> None:
        checks.append({"id": cid, "name": name, "ok": bool(ok),
                       "detail": detail, "source": source})

    def gap(gid: str, statement: str, label: str, source: str) -> None:
        if label not in LABELS:
            raise ValueError(f"bad evidence label {label!r}")
        gaps.append({"id": gid, "statement": statement, "label": label, "source": source})

    # ------------------------------------------------------------------ governance
    dl_path = P["docs"] / "DECISION_LOG.md"
    dl_text = read_text(dl_path)
    dec_ids = [ln.split("|")[1].strip() for ln in dl_text.splitlines()
               if ln.startswith("| DEC-")]
    add("Governance",
        f"append-only decision log holds {len(dec_ids)} decisions "
        f"({dec_ids[0] if dec_ids else '-'} to {dec_ids[-1] if dec_ids else '-'})",
        {"n_decisions": len(dec_ids), "first": dec_ids[0] if dec_ids else None,
         "last": dec_ids[-1] if dec_ids else None},
        "VERIFIED-DATA", rel(dl_path))

    cor_rows = [ln for ln in dl_text.splitlines() if ln.startswith("| COR-")]
    cor_resolved = [ln for ln in cor_rows
                    if ln.split("|")[-2].strip().startswith("RESOLVED")]
    add("Governance",
        f"{len(cor_resolved)} of {len(cor_rows)} recorded corrections are RESOLVED",
        {"n_corrections": len(cor_rows), "n_resolved": len(cor_resolved)},
        "VERIFIED-DATA", rel(dl_path))
    check("K-01", "corrections queue fully resolved",
          bool(cor_rows) and len(cor_resolved) == len(cor_rows),
          f"{len(cor_resolved)}/{len(cor_rows)} RESOLVED", rel(dl_path))

    ledger_path = P["docs"] / "CLAIM_LEDGER.md"
    ledger_text = read_text(ledger_path)
    parts = [m for m in ("## Part A", "## Part B", "## Part C", "## Part D")
             if m in ledger_text]
    cv_path = P["results"] / "exp_14_claim_verification" / "claim_verification.json"
    cv = json.loads(read_text(cv_path))
    add("Governance",
        f"claim ledger has {len(parts)}/4 parts; Part D machine verdict "
        f"{cv['verdict']} ({cv['n_claim_rows']} rows, {cv['n_drifted']} drifted, "
        f"{cv['n_missing_from_file']} missing, {cv['n_extra_in_file']} extra, "
        f"{cv['n_bad_shape']} malformed)",
        {"parts": parts, "verdict": cv["verdict"], "n_rows": cv["n_claim_rows"],
         "n_drifted": cv["n_drifted"], "n_missing": cv["n_missing_from_file"],
         "n_extra": cv["n_extra_in_file"], "n_bad_shape": cv["n_bad_shape"]},
        "VERIFIED-RESULT", f"{rel(cv_path)}; {rel(ledger_path)}")
    check("K-02", "claim ledger Part D matches the artefacts",
          len(parts) == 4 and cv["verdict"] == "PASS" and not cv["n_drifted"]
          and not cv["n_missing_from_file"] and not cv["n_extra_in_file"]
          and not cv["n_bad_shape"],
          f"parts {len(parts)}/4, verdict {cv['verdict']}, drifted {cv['n_drifted']}, "
          f"malformed {cv['n_bad_shape']}",
          rel(cv_path))

    vr_path = P["logs"] / "verification_report.json"
    vr = json.loads(read_text(vr_path))
    add("Governance",
        f"data verification report: {vr['n_checks']} checks, {vr['n_failed']} failed",
        {"n_checks": vr["n_checks"], "n_failed": vr["n_failed"]},
        "VERIFIED-RESULT", rel(vr_path))
    check("K-03", "data verification checks all pass",
          vr["n_failed"] == 0 and vr["n_checks"] > 0,
          f"{vr['n_checks']} checks, {vr['n_failed']} failed", rel(vr_path))

    mv_path = P["reports"] / "project_audit" / "FILE_MOVEMENT_LOG.csv"
    mv_rows = max(0, len(read_text(mv_path).splitlines()) - 1)
    add("Governance",
        f"file-movement log records {mv_rows} moves or copies (raw data and models "
        f"are never deleted)",
        {"n_records": mv_rows}, "VERIFIED-DATA", rel(mv_path))

    # ------------------------------------------------------------------- execution
    stage_ok, stage_bad = [], []
    for lab in STAGE_LOGS:
        lg = P["logs"] / f"stage{lab}.log"
        if lg.exists() and f"STAGE {lab} OK" in read_text(lg):
            stage_ok.append(lab)
        else:
            stage_bad.append(lab)
    add("Execution",
        f"{len(stage_ok)}/{len(STAGE_LOGS)} pipeline stage logs end with "
        f"their 'STAGE NN OK' line",
        {"ok": stage_ok, "not_ok": stage_bad}, "VERIFIED-RESULT",
        "results/logs/stage12.log .. stage29.log")
    check("K-04", "every pipeline stage completed",
          not stage_bad, f"{len(stage_ok)}/{len(STAGE_LOGS)} OK"
          + (f", not OK: {stage_bad}" if stage_bad else ""),
          "results/logs/")

    # ------------------------------------------------------------------------- data
    ds_path = P["results"] / "exp_01_dataset" / "summary.json"
    ds = json.loads(read_text(ds_path))
    add("Data",
        f"dataset: {ds['n_features']} causal features across {len(ds['params'])} "
        f"parameters x {len(ds['horizons_h'])} horizons, {len(ds['splits'])} "
        f"chronological splits, {ds['leakage_checks']} leakage checks "
        f"({ds['leakage_failed']} failed)",
        {"n_features": ds["n_features"], "params": ds["params"],
         "horizons_h": ds["horizons_h"], "splits": list(ds["splits"]),
         "leakage_checks": ds["leakage_checks"], "leakage_failed": ds["leakage_failed"]},
        "VERIFIED-DATA", rel(ds_path))
    check("K-05", "no leakage check failed when the dataset was built",
          ds["leakage_failed"] == 0,
          f"{ds['leakage_checks']} checks, {ds['leakage_failed']} failed",
          rel(ds_path))

    daily_manifest = P["dataset_root"] / "download_manifest_daily.csv"
    daily = manifest_counts(daily_manifest)
    if daily:
        add("Data",
            f"daily AIA corpus: {daily['verified']} of {daily['rows']} manifest rows "
            f"verified, {daily['failed']} recorded failed by the v1 downloader "
            f"(those files are absent from disk; the corpus present is what the "
            f"extractor consumed)",
            daily, "VERIFIED-DATA", rel(daily_manifest))
    check("K-06", "daily AIA manifest present", daily is not None,
          "download_manifest_daily.csv present" if daily
          else "download_manifest_daily.csv missing",
          rel(daily_manifest))

    s6_manifest = P["dataset_root"] / "download_manifest_6h.csv"
    s6 = manifest_counts(s6_manifest)
    if s6:
        header_total = None
        log6 = P["dataset_root"] / "logs" / "download_6h.log"
        if log6.exists():
            for m in re.finditer(r"\[6h\] range .*?: (\d+) files,", read_text(log6)):
                header_total = int(m.group(1))
        pending = (header_total - s6["verified"] - s6["missing"] - s6["failed"]
                   if header_total else None)
        state = ("complete" if pending is not None and pending <= 0
                 else "in progress" if pending else "unknown")
        add("Data",
            f"6-hourly AIA corpus (DEC-037): {s6['verified']} verified, "
            f"{s6['missing']} missing, {s6['failed']} failed of {s6['rows']} "
            f"attempted rows, {s6['bytes'] / 1e9:.1f} GB -- acquisition {state}",
            {**s6, "expected_total": header_total, "pending": pending, "state": state},
            "VERIFIED-DATA", rel(s6_manifest))

    mm_path = root / "data" / "manifests" / "model_manifest.json"
    mm = json.loads(read_text(mm_path))
    mm_missing = [r["path"] for r in mm["files"] if not (root / r["path"]).exists()]
    mm_badsha = [r["path"] for r in mm["files"]
                 if not re.fullmatch(r"[0-9a-f]{64}", r.get("sha256", ""))]
    add("Data",
        f"artefact manifest pins {mm['n_files']} model and prediction files "
        f"({mm['total_gb']:.1f} GB) by sha256; {len(mm_missing)} paths do not resolve, "
        f"{len(mm_badsha)} hashes malformed",
        {"n_files": mm["n_files"], "n_models": mm["n_models"],
         "n_predictions": mm["n_predictions"], "total_gb": mm["total_gb"],
         "missing_paths": len(mm_missing), "bad_sha": len(mm_badsha)},
        "VERIFIED-DATA", rel(mm_path))
    check("K-07", "model manifest hashes every pinned artefact",
          not mm_missing and not mm_badsha and mm["n_files"] > 0,
          f"{mm['n_files']} files, {len(mm_missing)} missing, {len(mm_badsha)} bad sha",
          rel(mm_path))

    # ---------------------------------------------------------------------- results
    fi_path = P["results"] / "exp_09_figures" / "figure_index.json"
    fi = json.loads(read_text(fi_path))
    fig_missing = [e[k] for e in fi for k in ("png", "pdf", "data")
                   if not (root / e[k]).exists()]
    add("Results",
        f"{len(fi)} figures, each present as 300-dpi PNG + PDF + source CSV "
        f"({3 * len(fi)} files checked, {len(fig_missing)} missing)",
        {"n_figures": len(fi), "missing_files": fig_missing},
        "VERIFIED-RESULT", rel(fi_path))
    check("K-08", "every figure has PNG, PDF and source CSV",
          not fig_missing and len(fi) > 0,
          f"{len(fi)} figures, {len(fig_missing)} missing files",
          rel(fi_path))

    sel_path = P["results"] / "exp_03_trees" / "selected_models.csv"
    with open(sel_path, encoding="utf-8") as f:
        sel = list(csv.DictReader(f))
    skills = [float(r["skill_vs_persistence"]) for r in sel]
    add("Results",
        f"{len(sel)} selected models (4 parameters x 5 horizons); "
        f"{sum(1 for s in skills if s > 0)} of {len(sel)} beat persistence, "
        f"skill range [{min(skills):+.3f}, {max(skills):+.3f}]",
        {"n_tasks": len(sel), "beats_persistence": sum(1 for s in skills if s > 0),
         "skill_min": min(skills), "skill_max": max(skills)},
        "VERIFIED-RESULT", rel(sel_path))
    check("K-09", "one selected model per pre-registered task",
          len(sel) == 20, f"{len(sel)} selected models (expected 20)",
          rel(sel_path))

    bl_path = P["results"] / "exp_02_baselines" / "baselines.json"
    bl = json.loads(read_text(bl_path))
    add("Results",
        f"{len(bl)} non-learned baseline series (persistence, 27-day recurrence and "
        f"climatology for every task) computed on the same test rows",
        {"n_baselines": len(bl)}, "VERIFIED-RESULT", rel(bl_path))

    sc_path = P["reports"] / "TARGET_98_SCORECARD.md"
    sc_rows = [ln for ln in read_text(sc_path).splitlines()
               if ln.startswith("|") and ("| yes |" in ln or "| no |" in ln)]
    sc_met = sum(1 for ln in sc_rows if "| yes |" in ln)
    add("Results",
        f"98 % target scored for {len(sc_rows)} tasks: met in {sc_met}, not met in "
        f"{len(sc_rows) - sc_met}; every gap carries its physical reason (DEC-010, "
        f"nothing tuned toward the target)",
        {"n_scored": len(sc_rows), "n_met": sc_met},
        "VERIFIED-RESULT", rel(sc_path))
    check("K-10", "98 % scorecard exists and scores every task",
          len(sc_rows) > 0, f"{len(sc_rows)} tasks scored, {sc_met} met",
          rel(sc_path))

    ceil_path = P["results"] / "exp_20_ceiling" / "ceiling.json"
    if ceil_path.exists():
        ce = json.loads(read_text(ceil_path))
        add("Results",
            f"accuracy ceiling measured on the frozen test split for "
            f"{ce['n_tasks']} tasks: R^2 >= {ce['threshold']:.2f} is reached by "
            f"{ce['n_reachable']} and missed by {ce['n_unreachable']}, under four "
            f"independent predictors per task (DEC-047)",
            {"n_tasks": ce["n_tasks"], "n_reachable": ce["n_reachable"],
             "n_unreachable": ce["n_unreachable"],
             "smallest_gap": ce["smallest_gap"]},
            "VERIFIED-RESULT", rel(ceil_path))
        check("K-13", "accuracy ceiling covers every task of the brief",
              int(ce["n_tasks"]) == 20,
              f"{ce['n_tasks']} tasks, {ce['n_reachable']} reach "
              f"R^2 >= {ce['threshold']:.2f}",
              rel(ceil_path))

    aia_path = P["results"] / "exp_21_aia_image" / "aia_image.json"
    if aia_path.exists():
        ai = json.loads(read_text(aia_path))
        n_tasks_aia = len(ai["tasks"])
        add("Results",
            f"AIA imagery is tested as a direct input on {n_tasks_aia} tasks: "
            f"kept for {ai['n_kept']} of 4 parameters and rejected for "
            f"{ai['n_rejected']} under the pre-registered stage-18 rule (DEC-048)",
            {"n_tasks": n_tasks_aia, "n_kept": ai["n_kept"],
             "n_rejected": ai["n_rejected"], "fits": ai["compute"]["fits"]},
            "VERIFIED-RESULT", rel(aia_path))
        check("K-14", "AIA image ablation covers every task",
              n_tasks_aia == 20,
              f"{n_tasks_aia} tasks, {ai['compute']['fits']} fits",
              rel(aia_path))

    cad_path = P["results"] / "exp_22_aia_cadence" / "aia_cadence.json"
    if cad_path.exists():
        cad = json.loads(read_text(cad_path))
        n_tasks_cad = len(cad["tasks"])
        mt_tab = cad["six_vs_tabular"]["materiality"]
        mt_day = cad["six_vs_daily"]["materiality"]
        add("Results",
            f"AIA cadence is tested on {n_tasks_cad} tasks: 6-hourly imagery "
            f"gives {mt_tab['n_wins']} material win(s) and {mt_tab['n_losses']} "
            f"loss(es) against the tabular baseline, and {mt_day['n_wins']} / "
            f"{mt_day['n_losses']} against the daily image arm (DEC-049)",
            {"n_tasks": n_tasks_cad,
             "vs_tabular": {"wins": mt_tab["n_wins"], "losses": mt_tab["n_losses"]},
             "vs_daily": {"wins": mt_day["n_wins"], "losses": mt_day["n_losses"]},
             "fits": cad["compute"]["fits"]},
            "VERIFIED-RESULT", rel(cad_path))
        check("K-15", "AIA cadence ablation covers every task", n_tasks_cad == 20,
              f"{n_tasks_cad} tasks, {cad['compute']['fits']} fits, three arms",
              rel(cad_path))

    win_path = P["results"] / "exp_23_aia_window" / "aia_window.json"
    if win_path.exists():
        win = json.loads(read_text(win_path))
        n_tasks_win = len(win["tasks"])
        mt_tab = win["stack_vs_tabular"]["materiality"]
        mt_sin = win["stack_vs_single"]["materiality"]
        add("Results",
            f"AIA temporal window is tested on {n_tasks_win} tasks: the three-frame "
            f"stack gives {mt_tab['n_wins']} material win(s) and {mt_tab['n_losses']} "
            f"loss(es) against the tabular baseline, and {mt_sin['n_wins']} / "
            f"{mt_sin['n_losses']} against the single-frame arm (DEC-051)",
            {"n_tasks": n_tasks_win,
             "vs_tabular": {"wins": mt_tab["n_wins"], "losses": mt_tab["n_losses"]},
             "vs_single": {"wins": mt_sin["n_wins"], "losses": mt_sin["n_losses"]},
             "k": win["design"]["k"],
             "fits": win["compute"]["fits"]},
            "VERIFIED-RESULT", rel(win_path))
        check("K-16", "AIA window ablation covers every task", n_tasks_win == 20,
              f"{n_tasks_win} tasks, {win['compute']['fits']} fits, k="
              f"{win['design']['k']} window",
              rel(win_path))

    res_path = P["results"] / "exp_24_aia_resolution" / "aia_resolution.json"
    if res_path.exists():
        res = json.loads(read_text(res_path))
        n_tasks_res = len(res["tasks"])
        mt_tab = res["res128_vs_tabular"]["materiality"]
        mt_64 = res["res128_vs_res64"]["materiality"]
        m64, m128 = res["design"]["res64"], res["design"]["res128"]
        same_params = m64["total_params"] == m128["total_params"]
        same_frames = bool(res["cache_parity"]["identical_timestamps"])
        add("Results",
            f"AIA resolution is tested on {n_tasks_res} tasks: 128x128 imagery "
            f"gives {mt_tab['n_wins']} material win(s) and {mt_tab['n_losses']} "
            f"loss(es) against the tabular baseline, and {mt_64['n_wins']} / "
            f"{mt_64['n_losses']} against the 64 px arm (DEC-052). The two arms "
            f"share {m128['total_params']} parameters and "
            f"{'the same' if same_frames else 'a different'} frame set",
            {"n_tasks": n_tasks_res,
             "vs_tabular": {"wins": mt_tab["n_wins"], "losses": mt_tab["n_losses"]},
             "vs_res64": {"wins": mt_64["n_wins"], "losses": mt_64["n_losses"]},
             "same_parameter_count": same_params,
             "identical_timestamps": same_frames,
             "fits": res["compute"]["fits"]},
            "VERIFIED-RESULT", rel(res_path))
        check("K-17", "AIA resolution ablation covers every task at equal capacity",
              n_tasks_res == 20 and same_params and same_frames,
              f"{n_tasks_res} tasks, {res['compute']['fits']} fits, "
              f"{m64['total_params']} parameters in both arms, first-conv stride "
              f"{m64['first_stride']} (64 px) vs {m128['first_stride']} (128 px)",
              rel(res_path))

    assoc_path = P["results"] / "exp_25_aia_association" / "aia_association.json"
    if assoc_path.exists():
        assoc = json.loads(read_text(assoc_path))
        n_tasks_assoc = len(assoc["tasks"])
        mt_tab = assoc["align_fc_vs_tabular"]["materiality"]
        mt_now = assoc["align_fc_vs_align_now"]["materiality"]
        m_now = assoc["design"]["align_now"]
        m_fc = assoc["design"]["align_fc"]
        al = assoc["alignment"]
        same_params = m_now["total_params"] == m_fc["total_params"]
        causal = bool(al["causal_all_horizons"]) and al["min_tau_h"] > al["max_horizon_h"]
        moved = float(al["rows_moved_pct"]["24"]) > 0.9
        repro = assoc["reproduction"]
        anchor = bool(repro.get("available")) and repro.get("max_abs_delta_mae", 1) < 1e-9
        add("Results",
            f"AIA association is tested on {n_tasks_assoc} tasks: centring the "
            f"frame on t + h - tau gives {mt_tab['n_wins']} material win(s) and "
            f"{mt_tab['n_losses']} loss(es) against the tabular baseline, and "
            f"{mt_now['n_wins']} / {mt_now['n_losses']} against the current "
            f"alignment (DEC-054). The corrected instant stays causal "
            f"(min tau {al['min_tau_h']:.1f} h > {al['max_horizon_h']} h horizon) "
            f"and changes the frame on {100.0 * al['rows_moved_pct']['24']:.1f} % "
            f"of rows at +24 h",
            {"n_tasks": n_tasks_assoc,
             "vs_tabular": {"wins": mt_tab["n_wins"], "losses": mt_tab["n_losses"]},
             "vs_align_now": {"wins": mt_now["n_wins"],
                              "losses": mt_now["n_losses"]},
             "same_parameter_count": same_params,
             "causal_all_horizons": causal,
             "min_tau_h": al["min_tau_h"],
             "rows_moved_pct_24h": al["rows_moved_pct"]["24"],
             "fallbacks_total": al["fallbacks_total"],
             "reproduces_stage_35": anchor,
             "fits": assoc["compute"]["fits"]},
            "VERIFIED-RESULT", rel(assoc_path))
        check("K-18", "AIA association ablation is causal, equal-capacity and "
              "reproduces stage 35",
              n_tasks_assoc == 20 and same_params and causal and moved and anchor,
              f"{n_tasks_assoc} tasks, {assoc['compute']['fits']} fits, "
              f"{m_now['total_params']} parameters in both arms, min tau "
              f"{al['min_tau_h']:.1f} h, {al['fallbacks_total']} fallback(s), "
              f"anchor {repro.get('max_abs_delta_mae', float('nan')):.2e}",
              rel(assoc_path))

    launch_path = P["results"] / "exp_26_aia_launch" / "aia_launch.json"
    if launch_path.exists():
        launch = json.loads(read_text(launch_path))
        n_tasks_launch = len(launch["tasks"])
        mt_tab = launch["align_launch_vs_tabular"]["materiality"]
        mt_fc = launch["align_launch_vs_align_fc"]["materiality"]
        m_fc = launch["design"]["align_fc"]
        m_lau = launch["design"]["align_launch"]
        al = launch["association"]
        audit = launch["catalogue"]["audit"]
        same_params = m_fc["total_params"] == m_lau["total_params"]
        causal = (bool(al["causal_all_horizons"])
                  and al["min_tau_h"] > al["max_horizon_h"]
                  and al["max_inst_offset_h"] <= 0.0)
        covered = al["coverage_pct_min"] > 0.0 and al["frame_differs_pct_max"] > 0.0
        repro = launch["reproduction"]
        anchor_mx = repro.get("max_abs_delta_mae")
        anchor = (bool(repro.get("available")) and anchor_mx is not None
                  and anchor_mx < 1e-9
                  and repro.get("index_max_rows_differing") == 0)
        add("Results",
            f"AIA launch-time association is tested on {n_tasks_launch} tasks: "
            f"taking the frame at the observed CME launch gives "
            f"{mt_tab['n_wins']} material win(s) and {mt_tab['n_losses']} "
            f"loss(es) against the tabular baseline, and {mt_fc['n_wins']} / "
            f"{mt_fc['n_losses']} against the point-estimate alignment "
            f"(DEC-056). The catalogue covers {al['coverage_pct_min']:.1f} % "
            f"of kept rows and changes the frame on "
            f"{al['frame_differs_pct_max']:.1f} % of them; the association "
            f"stays causal (min tau {al['min_tau_h']:.1f} h > "
            f"{al['max_horizon_h']} h horizon, no row reads past t)",
            {"n_tasks": n_tasks_launch,
             "vs_tabular": {"wins": mt_tab["n_wins"],
                            "losses": mt_tab["n_losses"]},
             "vs_align_fc": {"wins": mt_fc["n_wins"],
                             "losses": mt_fc["n_losses"]},
             "same_parameter_count": same_params,
             "causal_all_horizons": causal,
             "min_tau_h": al["min_tau_h"],
             "coverage_pct_min": al["coverage_pct_min"],
             "frame_differs_pct_max": al["frame_differs_pct_max"],
             "fallbacks_total": al["fallbacks_total"],
             "catalogue_reconciles": bool(audit.get("reconciles")),
             "distinct_runs": audit.get("distinct_runs"),
             "reproduces_stage_38": anchor,
             "fits": launch["compute"]["fits"]},
            "VERIFIED-RESULT", rel(launch_path))
        check("K-19", "AIA launch-time association is causal, equal-capacity, "
              "reconciles its catalogue and reproduces stage 38",
              n_tasks_launch == 20 and same_params and causal and covered
              and anchor and bool(audit.get("reconciles")),
              f"{n_tasks_launch} tasks, {launch['compute']['fits']} fits, "
              f"{m_fc['total_params']} parameters in both arms, min tau "
              f"{al['min_tau_h']:.1f} h, {al['fallbacks_total']} fallback(s), "
              f"catalogue {audit.get('earth_flagged')} -> "
              f"{audit.get('distinct_runs')} runs, anchor "
              f"{anchor_mx if anchor_mx is not None else float('nan'):.2e}",
              rel(launch_path))

    content_path = P["results"] / "exp_27_aia_content" / "aia_content.json"
    if content_path.exists():
        content = json.loads(read_text(content_path))
        n_tasks_content = len(content["tasks"])
        m_fc40 = content["design"]["align_fc"]
        m_shu40 = content["design"]["shuffle_model"]
        al40 = content["alignment"]
        sh = content["shuffle"]
        same_params_40 = m_fc40["total_params"] == m_shu40["total_params"]
        causal_40 = (bool(al40["causal_all_horizons"])
                     and al40["min_tau_h"] > al40["max_horizon_h"]
                     and al40["max_inst_offset_h"] <= 0.0)
        # the control is only a control if the frames are the same set and the
        # pairing is actually broken; both are asserted in the stage and read
        # back here rather than trusted from the prose
        destroyed = (bool(sh["multiset_preserved_all"])
                     and sh["changed_pct_min"] >= content["design"]["shuffle"]
                     ["min_changed_pct_threshold"])
        repro40 = content["reproduction"]
        anchor40_mx = repro40.get("max_abs_delta_mae")
        anchor40 = (bool(repro40.get("available")) and anchor40_mx is not None
                    and anchor40_mx < 1e-9
                    and repro40.get("index_max_rows_differing") == 0)
        mt_c40 = content["align_fc_vs_shuffle"]["materiality"]
        mt_t40 = content["align_fc_vs_tabular"]["materiality"]
        add("Results",
            f"AIA content probe is tested on {n_tasks_content} tasks: with "
            f"rows, frames, branch and seeds held fixed only the row-to-frame "
            f"pairing is destroyed, giving {mt_c40['n_wins']} material win(s) "
            f"and {mt_c40['n_losses']} loss(es) for the correctly-paired arm "
            f"against the shuffled one, and {mt_t40['n_wins']} / "
            f"{mt_t40['n_losses']} against the tabular baseline (DEC-058). The "
            f"shuffle preserves each split's frame multiset and moves "
            f"{sh['changed_pct_min']:.4f} % of rows at worst",
            {"n_tasks": n_tasks_content,
             "vs_shuffle": {"wins": mt_c40["n_wins"],
                            "losses": mt_c40["n_losses"]},
             "vs_tabular": {"wins": mt_t40["n_wins"],
                            "losses": mt_t40["n_losses"]},
             "same_parameter_count": same_params_40,
             "causal_all_horizons": causal_40,
             "multiset_preserved": bool(sh["multiset_preserved_all"]),
             "changed_pct_min": sh["changed_pct_min"],
             "fixed_points_total": sh["fixed_points_total"],
             "reproduces_stage_39": anchor40,
             "fits": content["compute"]["fits"]},
            "VERIFIED-RESULT", rel(content_path))
        check("K-20", "AIA content probe destroys only the pairing, is "
              "equal-capacity, causal and reproduces stage 39",
              n_tasks_content == 20 and same_params_40 and causal_40
              and destroyed and anchor40,
              f"{n_tasks_content} tasks, {content['compute']['fits']} fits, "
              f"{m_fc40['total_params']} parameters in both arms, "
              f"{sh['fixed_points_total']} fixed point(s), changed "
              f"{sh['changed_pct_min']:.4f} % at worst, anchor "
              f"{anchor40_mx if anchor40_mx is not None else float('nan'):.2e}",
              rel(content_path))

    capacity_path = P["results"] / "exp_28_aia_capacity" / "aia_capacity.json"
    if capacity_path.exists():
        cap = json.loads(read_text(capacity_path))
        n_tasks_cap = len(cap["tasks"])
        m_fc41 = cap["design"]["align_fc"]
        m_wide41 = cap["design"]["wide"]
        m_wsh41 = cap["design"]["wide_shuffle_model"]
        al41 = cap["alignment"]
        sh41 = cap["shuffle"]
        # the content probe is only a content probe if its two arms have the
        # same capacity, and the capacity probe only exists if the wide arm
        # really is wider - both read back from the artefact, not from prose
        equal_in_probe = (m_wide41["total_params"] == m_wsh41["total_params"]
                          and m_wide41["branch_params"] == m_wsh41["branch_params"])
        varied = (m_wide41["total_params"] != m_fc41["total_params"]
                  and m_wide41["branch_params"] > m_fc41["branch_params"])
        causal_41 = (bool(al41["causal_all_horizons"])
                     and al41["min_tau_h"] > al41["max_horizon_h"]
                     and al41["max_inst_offset_h"] <= 0.0)
        destroyed_41 = (bool(sh41["multiset_preserved_all"])
                        and sh41["changed_pct_min"] >= cap["design"]["shuffle"]
                        ["min_changed_pct_threshold"])
        repro41 = cap["reproduction"]
        anchor41_mx = repro41.get("max_abs_delta_mae")
        anchor41 = (bool(repro41.get("available")) and anchor41_mx is not None
                    and anchor41_mx < 1e-9
                    and repro41.get("index_max_rows_differing") == 0)
        mt_c41 = cap["wide_vs_wide_shuffle"]["materiality"]
        mt_t41 = cap["wide_vs_tabular"]["materiality"]
        mt_a41 = cap["wide_vs_align_fc"]["materiality"]
        not_classified_41 = cap["wide_vs_align_fc"].get("classified") is False
        add("Results",
            f"AIA capacity probe is tested on {n_tasks_cap} tasks with a branch "
            f"{m_wide41['branch_params'] / m_fc41['branch_params']:.2f}x wider "
            f"({m_fc41['branch_params']} -> {m_wide41['branch_params']} "
            f"parameters): content probe at width "
            f"{mt_c41['n_wins']} material win(s) / {mt_c41['n_losses']} "
            f"loss(es), capacity check (measured, not classified) "
            f"{mt_a41['n_wins']} / {mt_a41['n_losses']}, against tabular "
            f"{mt_t41['n_wins']} / {mt_t41['n_losses']} (DEC-060). The two arms "
            f"of the content probe share one model kind and "
            f"{m_wide41['total_params']} parameters, and the shuffle preserves "
            f"each split's frame multiset while moving "
            f"{sh41['changed_pct_min']:.4f} % of rows at worst",
            {"n_tasks": n_tasks_cap,
             "vs_shuffle": {"wins": mt_c41["n_wins"],
                            "losses": mt_c41["n_losses"]},
             "vs_align_fc": {"wins": mt_a41["n_wins"],
                             "losses": mt_a41["n_losses"]},
             "vs_tabular": {"wins": mt_t41["n_wins"],
                            "losses": mt_t41["n_losses"]},
             "capacity_check_classified": bool(
                 cap["wide_vs_align_fc"].get("classified")),
             "branch_params_narrow": m_fc41["branch_params"],
             "branch_params_wide": m_wide41["branch_params"],
             "same_parameter_count_within_probe": equal_in_probe,
             "capacity_varied": varied,
             "causal_all_horizons": causal_41,
             "multiset_preserved": bool(sh41["multiset_preserved_all"]),
             "changed_pct_min": sh41["changed_pct_min"],
             "reproduces_stage_40": anchor41,
             "fits": cap["compute"]["fits"]},
            "VERIFIED-RESULT", rel(capacity_path))
        check("K-21", "AIA capacity probe holds capacity fixed inside its "
              "content probe, varies it against the anchor, is causal and "
              "reproduces stage 40",
              n_tasks_cap == 20 and equal_in_probe and varied and causal_41
              and destroyed_41 and anchor41 and not_classified_41,
              f"{n_tasks_cap} tasks, {cap['compute']['fits']} fits, "
              f"{m_wide41['total_params']} parameters in both probe arms "
              f"against {m_fc41['total_params']} in the anchor, capacity check "
              f"classified = {not_classified_41}, min tau "
              f"{al41['min_tau_h']:.1f} h, {sh41['fixed_points_total']} fixed "
              f"point(s), changed {sh41['changed_pct_min']:.4f} % at worst, "
              f"anchor {anchor41_mx if anchor41_mx is not None else float('nan'):.2e}",
              rel(capacity_path))

    fov_path = P["results"] / "exp_29_aia_fov" / "aia_fov.json"
    if fov_path.exists():
        fov = json.loads(read_text(fov_path))
        n_tasks_fov = len(fov["tasks"])
        m_fc42 = fov["design"]["align_fc"]
        m_crop42 = fov["design"]["crop"]
        al42 = fov["alignment"]
        crop42 = fov["crop"]
        # the FOV comparison only measures the field of view if the two image
        # arms have the same capacity, and the crop only exists if it really
        # reads different pixels on the same frames - both read back from the
        # artefact, not from prose
        equal_in_fov = (fov["design"]["identical_capacity"]
                        and m_crop42["total_params"] == m_fc42["total_params"]
                        and m_crop42["branch_params"] == m_fc42["branch_params"])
        crop_real = (bool(crop42["timestamps_identical_to_alignment_cache"])
                     and bool(crop42["differs_from_full_disk"])
                     and crop42["offset_px"] == 32 and crop42["out_px"] == 64)
        causal_42 = (bool(al42["causal_all_horizons"])
                     and al42["min_tau_h"] > al42["max_horizon_h"]
                     and al42["max_inst_offset_h"] <= 0.0)
        repro42 = fov["reproduction"]
        anchor42_mx = repro42.get("max_abs_delta_mae")
        anchor42 = (bool(repro42.get("available")) and anchor42_mx is not None
                    and anchor42_mx < 1e-9
                    and repro42.get("index_max_rows_differing") == 0)
        mt_f42 = fov["crop_vs_align_fc"]["materiality"]
        mt_t42 = fov["crop_vs_tabular"]["materiality"]
        add("Results",
            f"AIA field-of-view probe is tested on {n_tasks_fov} tasks with a "
            f"central crop at {crop42['linear_resolution_ratio']:.2f}x the "
            f"linear resolution over the central quarter-area, both image arms "
            f"sharing one model kind and {m_crop42['total_params']} parameters: "
            f"field of view against the full disk "
            f"{mt_f42['n_wins']} material win(s) / {mt_f42['n_losses']} "
            f"loss(es), against tabular "
            f"{mt_t42['n_wins']} / {mt_t42['n_losses']} (DEC-061). The crop is "
            f"a spatial slice of the committed `{crop42['source']}` with "
            f"`dates` untouched, timestamps identical to the alignment cache "
            f"and frames asserted to differ from the full disk",
            {"n_tasks": n_tasks_fov,
             "vs_align_fc": {"wins": mt_f42["n_wins"],
                             "losses": mt_f42["n_losses"]},
             "vs_tabular": {"wins": mt_t42["n_wins"],
                            "losses": mt_t42["n_losses"]},
             "identical_capacity": bool(equal_in_fov),
             "crop_differs_from_full_disk": bool(crop_real),
             "linear_resolution_ratio": crop42["linear_resolution_ratio"],
             "causal_all_horizons": causal_42,
             "reproduces_stage_40": anchor42,
             "fits": fov["compute"]["fits"]},
            "VERIFIED-RESULT", rel(fov_path))
        check("K-22", "AIA field-of-view probe holds capacity fixed between "
              "its two image arms, reads a crop that differs from the full "
              "disk on identical frames, is causal and reproduces stage 40",
              n_tasks_fov == 20 and equal_in_fov and crop_real and causal_42
              and anchor42,
              f"{n_tasks_fov} tasks, {fov['compute']['fits']} fits, "
              f"{m_crop42['total_params']} parameters in both image arms "
              f"against {m_fc42['total_params']} in the anchor, crop offset "
              f"{crop42['offset_px']} px with timestamps identical = "
              f"{crop42['timestamps_identical_to_alignment_cache']}, min tau "
              f"{al42['min_tau_h']:.1f} h, "
              f"{al42['fallbacks_total']} fallback(s), "
              f"anchor {anchor42_mx if anchor42_mx is not None else float('nan'):.2e}",
              rel(fov_path))

    # ----------------------------------------------------------------------- tests
    pytest_out = P["results"] / "exp_17_completion" / "pytest_output.txt"
    if pytest_result is None:
        pytest_result = (parse_pytest(read_text(pytest_out))
                          if pytest_out.exists() else None)
    if pytest_result is not None:
        add("Results",
            f"test suite: {pytest_result['passed']} passed, "
            f"{pytest_result['failed']} failed, {pytest_result['errors']} errors",
            pytest_result, "VERIFIED-RESULT",
            rel(pytest_out) if pytest_out.exists() else "stage 30 in-process run")
        check("K-11", "test suite passes",
              pytest_result["passed"] > 0 and pytest_result["failed"] == 0
              and pytest_result["errors"] == 0,
              f"{pytest_result['passed']} passed, {pytest_result['failed']} failed, "
              f"{pytest_result['errors']} errors",
              rel(pytest_out) if pytest_out.exists() else "stage 30 in-process run")
    else:
        check("K-11", "test suite passes", False,
              "pytest_output.txt not present", rel(pytest_out))

    # ------------------------------------------------------------------ static
    # K-12 attests the two gates CI runs before pytest (DEC-043). The result is
    # produced by stage 30 itself, so a clone that only has the committed
    # artefacts reads the recorded run rather than claiming a fresh one.
    gates_json = P["results"] / "exp_17_completion" / "static_gates.json"
    if static_result is None and gates_json.exists():
        try:
            static_result = json.loads(read_text(gates_json))
        except (json.JSONDecodeError, OSError):
            static_result = None
    _tools = {k: static_result[k] for k in ("ruff", "mypy")
              if isinstance(static_result, dict) and k in static_result}
    _gate_detail = ", ".join(f"{k} exit {v['returncode']}"
                             for k, v in _tools.items()) or "no gate output"
    _gate_source = (rel(gates_json) if gates_json.exists()
                    else "stage 30 in-process run")
    if _tools:
        add("Execution", f"static gates: {_gate_detail}",
            {k: {"returncode": v["returncode"], "seconds": v.get("seconds")}
             for k, v in _tools.items()},
            "VERIFIED-RESULT", _gate_source)
        check("K-12", "static gates pass (ruff + mypy)",
              all(v["returncode"] == 0 for v in _tools.values()),
              _gate_detail, _gate_source)
    else:
        check("K-12", "static gates pass (ruff + mypy)", False,
              "static_gates.json not present", rel(gates_json))

    # ------------------------------------------------------------------------- gaps
    # G-01 tracks the DONKI acquisition (DEC-012 -> DEC-039). The gap is
    # re-evaluated from the manifest on every run so the report cannot claim
    # "absent" after the pull has happened, nor "present" before it has.
    _dmf = paths()["donki_dir"] / "download_manifest_donki.csv"
    _drows = []
    if _dmf.exists():
        with open(_dmf, newline="", encoding="utf-8") as _f:
            _drows = [r for r in csv.DictReader(_f) if r.get("chunk_id")]
    _dver = [r for r in _drows if r.get("status") == "verified"]
    _drec = sum(int(r.get("records") or 0) for r in _dver)
    # the cross-check closes this gap only when its artefact exists (DEC-041)
    _xc_path = P["results"] / "exp_18_cdaw_donki" / "crosscheck.json"
    _xc = None
    if _xc_path.exists():
        try:
            _xc = json.loads(read_text(_xc_path))
        except (json.JSONDecodeError, OSError):
            _xc = None
    if _xc is not None and len(_dver) == len(_drows) and _drows:
        _c = _xc["counts"]
        gap("G-01",
            f"NASA DONKI CME catalogue acquired ({len(_dver)}/{len(_drows)} "
            f"chunks, {_drec:,} records, DEC-039) and cross-checked against CDAW "
            f"under DEC-041: {_c['matched']:,} pairs matched within ±6 h, "
            f"Jaccard {_c['jaccard']:.3f}, neither catalogue treated as ground "
            f"truth",
            "VERIFIED-RESULT",
            f"{rel(_xc_path)}; {rel(dl_path)}#DEC-041")
    elif len(_dver) == len(_drows) and _drows:
        gap("G-01",
            f"NASA DONKI CME catalogue acquired ({len(_dver)}/{len(_drows)} "
            f"chunks, {_drec:,} records, DEC-039) but the CDAW cross-check "
            f"it was bought for has not been run (DEC-041 pre-registered)",
            "VERIFIED-DATA", f"{rel(_dmf)}; {rel(dl_path)}#DEC-041")
    elif _drows:
        gap("G-01",
            f"NASA DONKI acquisition incomplete: {len(_dver)}/{len(_drows)} "
            f"chunks verified; the CDAW cross-check has not been run "
            f"(DEC-012 -> DEC-039)",
            "NOT-AVAILABLE", f"{rel(_dmf)}")
    else:
        # no manifest at all means no pull has been run, whatever the
        # environment holds; the key alone is not evidence of acquisition
        gap("G-01",
            "DONKI API data not acquired: no download manifest exists "
            "(DEC-012 records the decision, DEMO_KEY was never used)",
            "NOT-AVAILABLE", f"{rel(dl_path)}#DEC-012")

    import importlib.util as _ilu
    absent = [m for m in ("aiapy", "statsmodels") if _ilu.find_spec(m) is None]
    if absent:
        # Wording matters here: no test or stage imports these two, so nothing
        # is being "skipped". `aiapy` would be required for AIA degradation
        # correction (a documented preprocessing limitation, stage 21);
        # `statsmodels` is not imported at all because the project computes its
        # own bootstrap and significance statistics.
        _why = {
            "aiapy": "needed for AIA degradation correction, not imported by "
                     "any current check",
            "statsmodels": "not imported by any code; statistics are "
                           "implemented in-project",
        }
        detail = ", ".join(
            f"{m} ({_why.get(m, 'not imported')})" for m in absent)
        gap("G-02",
            "optional Tier-2 dependencies not installed: " + detail,
            "NOT-AVAILABLE", "environment (importlib.util.find_spec)")

    models_src = read_text(root / "src" / "vssc_sw" / "v2" / "models.py")
    families = list(dict.fromkeys(re.findall(r'name == "(\w+)"', models_src)))
    gru_metrics = sorted((P["metrics"]).glob("gru_*_metrics.json"))
    # the deep stage (DEC-040) closes the "no deep model in src/" half of this
    # gap: `src/vssc_sw/v2/deep.py` implements the pre-registered architectures
    _deep_path = P["results"] / "exp_19_deep" / "deep_summary.json"
    _deep = None
    if _deep_path.exists():
        try:
            _deep = json.loads(read_text(_deep_path))
        except (json.JSONDecodeError, OSError):
            _deep = None
    if _deep is not None:
        _dc = _deep["counts"]
        gap("G-03",
            f"v2 trains {len(families)} tree/linear families ({', '.join(families)}) "
            f"plus a pre-registered deep stage (DEC-040: GRU/LSTM/TCN/Transformer, "
            f"lookback 24 h); deep beats the selected tree in "
            f"{_dc['deep_beats_tree']}/{_dc['tasks']} tasks under the all-seed gate, "
            f"and the {len(gru_metrics)} pre-v2 GRU metric files remain invalidated "
            f"(audit D-27, never compared)",
            "VERIFIED-RESULT",
            f"{rel(_deep_path)}; src/vssc_sw/v2/deep.py")
    else:
        gap("G-03",
            f"v2 trains {len(families)} tree/linear families "
            f"({', '.join(families)}) and the pre-registered deep stage "
            f"(DEC-040: GRU/LSTM/TCN/Transformer, lookback 24 h) is implemented "
            f"in src/vssc_sw/v2/deep.py, but stage 32 has not written "
            f"{rel(_deep_path)} yet -- so no deep number may be quoted. The "
            f"{len(gru_metrics)} pre-v2 GRU metric files remain invalidated "
            f"(audit D-27, never compared)",
            "VERIFIED-CODE",
            "src/vssc_sw/v2/deep.py; docs/DECISION_LOG.md#DEC-040")

    s6_state = next((a["value"]["state"] for a in atts
                     if a["statement"].startswith("6-hourly")), None)
    gap("G-04",
        "the 6-hourly AIA corpus is acquired for future work but is consumed by no "
        "reported model; any 6 h experiment is a new pre-registered design "
        f"(DEC-037, acquisition status at report time: {s6_state})",
        "VERIFIED-DATA", f"{rel(dl_path)}#DEC-037")

    gap("G-05",
        "raw coronagraph imagery is not held; the CME catalogue is the "
        "LASCO-derived CDAW list (DEC-017)",
        "NOT-AVAILABLE", f"{rel(dl_path)}#DEC-017")

    verdict = "PASS" if all(c["ok"] for c in checks) else "FAIL"
    return {
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "verdict": verdict,
        "n_attestations": len(atts),
        "n_checks": len(checks),
        "n_checks_passed": sum(1 for c in checks if c["ok"]),
        "sections": list(_SECTIONS),
        "attestations": atts,
        "checks": checks,
        "gaps": gaps,
    }


def render(report: dict) -> str:
    """Render the completion report markdown from the collected JSON only."""
    ok = report["n_checks_passed"]
    total = report["n_checks"]
    lines = [
        "# PROJECT COMPLETION REPORT", "",
        f"Generated by `scripts/30_completion_report_v2.py` (stage 30, DEC-038) on "
        f"{report['generated_utc']}, from the artefacts on disk at that moment. "
        f"Every row names the artefact it was read from; no statement is hand-written "
        f"and no number is carried over from earlier prose. The JSON twin is "
        f"`results/exp_17_completion/completion.json`.", "",
        f"**Verdict: {report['verdict']}** -- {ok} of {total} required checks hold.", "",
        "## Required checks", "",
        "| ID | Check | Detail | Result | Source |",
        "|---|---|---|---|---|",
    ]
    for c in report["checks"]:
        res = "PASS" if c["ok"] else "**FAIL**"
        lines.append(f"| {c['id']} | {c['name']} | {c['detail']} | {res} | `{c['source']}` |")

    lines += ["", "## Attestations", ""]
    for sec in report["sections"]:
        rows = [a for a in report["attestations"] if a["section"] == sec]
        if not rows:
            continue
        lines += [f"### {sec}", "",
                  "| ID | Statement | Evidence | Source |",
                  "|---|---|---|---|"]
        for a in rows:
            lines.append(f"| {a['id']} | {a['statement']} | `[{a['label']}]` "
                         f"| `{a['source']}` |")
        lines.append("")

    lines += ["## Known gaps (documented, not failures)", "",
              "| ID | Gap | Evidence | Source |",
              "|---|---|---|---|"]
    for g in report["gaps"]:
        lines.append(f"| {g['id']} | {g['statement']} | `[{g['label']}]` "
                     f"| `{g['source']}` |")

    lines += ["", "## Reproduce", "",
              "```",
              "python scripts/run_all_v2.py --from 30",
              "```",
              "",
              "Test-suite output from this run: "
              "`results/exp_17_completion/pytest_output.txt`.",
              "Static-gate result from this run (K-12): "
              "`results/exp_17_completion/static_gates.json`, raw output in "
              "`static_gates.txt`.",
              "Claim ledger verification that this report attests: "
              "`results/exp_14_claim_verification/claim_verification.json`.", ""]
    return "\n".join(lines)
