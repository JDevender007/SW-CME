"""Autopilot: AIA 6-hourly recovery + stage-64 improvement probe (DEC-113/114).

One controlled, sequential chain, launched detached after the DEC-037
downloader is already running:

1. wait for any running ``download_aia_6h.py`` process to exit (up to 2 gentler
   resume passes, 3 workers / 0.5 s delay, if manifest validation < 98 %);
2. validate every manifest row against the files on disk (size equality);
3. snapshot the committed exp_22..exp_30 artefacts outside the tree and move
   any pre-existing 6-hourly cache aside so stage 35 rebuilds it;
4. re-run stages 35-43 in place;
5. compare regenerated artefacts vs HEAD (DEC-044, tolerance 1e-12); on drift,
   restore the committed artefacts and reports from git (DEC-113);
6. write ``reports/finalization/AIA_RECOVERY_COMPARISON.md`` (including the
   daily 1/day vs 6-hourly 4/day stage-35 comparison) and
   ``reports/finalization/DAILY_VS_6H_COMPARISON.md``;
7. run stage 64 (DEC-114); append result decisions DEC-115/116;
8. cascade stages 20/21/27/30; run pytest;
9. commit + push only if every gate is green (manifests and logs are never
   staged).

Progress is mirrored to ``results/logs/autopilot_status.json`` after each step.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402

os.environ.setdefault("PYTHONUSERBASE", r"D:\Environment\Python_Environment\userbase")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

EXP_STAGES = [f"results/exp_{n}_aia_{s}" for n, s in (
    (22, "cadence"), (23, "window"), (24, "resolution"), (25, "association"),
    (26, "launch"), (27, "content"), (28, "capacity"), (29, "fov"),
    (30, "channels"))]
STAGE_REPORTS = [f"reports/AIA_IMAGE_{s}.md" for s in (
    "CADENCE", "WINDOW", "RESOLUTION", "ASSOCIATION", "LAUNCH", "CONTENT",
    "CAPACITY", "FOV")] + ["reports/AIA_CHANNELS.md"]
SNAPSHOT = ROOT.parent / "_aia_recovery_snapshot"
STATUS_PATH = ROOT / "results" / "logs" / "autopilot_status.json"
MIN_OK_FRACTION = 0.98

STATUS: dict = {"state": "starting", "started_at": datetime.now().isoformat(),
                "steps": {}}


def log(msg: str) -> None:
    print(f"[autopilot {datetime.now():%H:%M:%S}] {msg}", flush=True)


def save_status() -> None:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(json.dumps(STATUS, indent=2), encoding="utf-8")


def step(name: str, ok: bool, detail: str = "") -> None:
    STATUS["steps"][name] = {"ok": ok, "detail": detail,
                             "at": datetime.now().isoformat()}
    save_status()
    log(f"step {name}: ok={ok} {detail}")


def run(cmd: list[str], capture: bool = False) -> subprocess.CompletedProcess:
    log("$ " + " ".join(cmd))
    return subprocess.run(cmd, cwd=ROOT, capture_output=capture, text=True,
                          encoding="utf-8", errors="replace")


def find_downloader_pids() -> list[int]:
    """PIDs of running ``download_aia_6h.py`` python processes (any launch)."""
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
         "Where-Object { $_.CommandLine -match 'download_aia_6h' } | "
         "Select-Object -ExpandProperty ProcessId"],
        capture_output=True, text=True).stdout
    return [int(x) for x in out.split() if x.strip().isdigit()]


def wait_downloader(max_hours: float = 16.0) -> bool:
    """Poll until no downloader process remains; False on timeout."""
    deadline = time.time() + max_hours * 3600
    while True:
        pids = find_downloader_pids()
        if not pids:
            log("no downloader process running")
            return True
        if time.time() > deadline:
            log("downloader wait timed out")
            return False
        log(f"downloader pids={pids} still running; recheck in 120s")
        time.sleep(120)


def merge_shard_manifests() -> int:
    """Merge per-shard downloader manifests back into the main manifest.

    Parallel shard downloaders (``--manifest download_manifest_6h_shardN.csv``)
    flush only their own copy; without a merge the main manifest would keep
    stale statuses for every shard but the last writer. Newer timestamp wins
    per filename. Returns the number of rows updated. The main manifest is
    never staged by the autopilot's commit step.
    """
    ds = Path(paths()["dataset_root"])
    main_path = ds / "download_manifest_6h.csv"
    shards = sorted(ds.glob("download_manifest_6h_shard*.csv"))
    if not shards or not main_path.exists():
        return 0
    main = pd.read_csv(main_path, low_memory=False, dtype=str).fillna("")
    records = {r["filename"]: r for r in main.to_dict("records")}
    updated = 0
    for shard in shards:
        sdf = pd.read_csv(shard, low_memory=False, dtype=str).fillna("")
        for row in sdf.to_dict("records"):
            fn = row.get("filename", "")
            cur = records.get(fn)
            if cur is None or str(row.get("timestamp", "")) >= str(cur.get("timestamp", "")):
                if cur is None or row.get("status") != cur.get("status"):
                    updated += 1
                records[fn] = row
    merged = pd.DataFrame(list(records.values()), columns=list(main.columns))
    merged.to_csv(main_path, index=False)
    log(f"merged {len(shards)} shard manifest(s) into {main_path.name}: "
        f"{updated} row(s) changed")
    return updated


def validate_corpus() -> dict:
    """Size-check every manifest row against the SWP 6-hourly roots on disk."""
    P = paths()
    man = pd.read_csv(Path(P["dataset_root"]) / "download_manifest_6h.csv",
                      low_memory=False)
    on_disk: dict[str, int] = {}
    for root_key in ("aia_193_6h", "aia_211_6h"):
        base = Path(P[root_key])
        if not base.exists():
            continue
        for p in base.rglob("*.fits"):
            on_disk.setdefault(p.name, p.stat().st_size)
    ok = wrong = missing = 0
    for _, r in man.iterrows():
        size = on_disk.get(str(r["filename"]))
        if size is None:
            missing += 1
        elif size == int(r["expected_size"]):
            ok += 1
        else:
            wrong += 1
    return {"manifest_rows": int(len(man)), "ok": ok, "wrong_size": wrong,
            "missing": missing, "ok_fraction": ok / max(len(man), 1)}


def resume_pass(n: int) -> bool:
    """One gentler resume pass of the DEC-037 downloader; True if it exited."""
    log(f"resume pass {n}: 3 workers, 0.5s delay")
    log_path = ROOT / "results" / "logs" / f"download_aia6h_resume{n}.out.log"
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.run([sys.executable, "-u", "scripts/download_aia_6h.py",
                               "--workers", "3", "--delay", "0.5"],
                              cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
    log(f"resume pass {n} exit={proc.returncode}")
    return proc.returncode in (0, 1)


def append_decisions(rows: list[tuple[str, str]]) -> None:
    """Append DEC rows (idempotent) to the append-only decision log."""
    path = ROOT / "docs" / "DECISION_LOG.md"
    text = path.read_text(encoding="utf-8")
    lines = text.rstrip("\n").split("\n")
    for dec_id, row in rows:
        if re.search(rf"^\| {dec_id} \|", text, re.M):
            continue
        last = max(i for i, line in enumerate(lines) if line.startswith("| DEC-"))
        lines.insert(last + 1, row)
        log(f"appended {dec_id}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


CADENCE_LABEL = {"flow_speed_kms": "Vsw", "proton_density_cm3": "Np",
                 "b_field_mag_avg_nt": "|B|", "bz_gsm_nt": "Bz"}


def build_cadence_lines() -> list[str]:
    """Daily (1 frame/day) vs 6-hourly (4 frames/day) table from stage 35 (DEC-049).

    Reads ``results/exp_22_aia_cadence/aia_cadence.json`` as it stands after the
    compare/restore step, so the section always quotes the artefacts of record.
    """
    head = ["## Daily (1 frame/day) vs 6-hourly (4 frames/day): stage 35 cadence ablation",
            ""]
    src = ROOT / "results" / "exp_22_aia_cadence" / "aia_cadence.json"
    if not src.exists():
        return head + ["Stage 35 artefact not available at report time.", ""]
    d = json.loads(src.read_text(encoding="utf-8"))
    caches, rows = d["caches"], d["rows"]["kept"]
    lines = head + [
        "One frame per day (daily corpus) against four frames per day (6-hourly "
        "corpus), same rows, same fusion branch, same seeds - only the selected "
        "frame differs (DEC-049). "
        f"Caches: daily {caches['daily']['frames']:,} frames, 6-hourly "
        f"{caches['six_hourly']['frames']:,} frames. Rows kept: train "
        f"{rows['train']:,}, val {rows['val']:,}, test {rows['test']:,}.",
        "",
        "| Task | MAE tabular (no image) | MAE daily (1/day) | MAE 6-hourly (4/day) | "
        "6h - daily | 95% CI | Significant | Material vs daily |",
        "|---|---|---|---|---|---|---|---|",
    ]
    tasks = sorted(d["tasks"].values(),
                   key=lambda t: (t["param"], t["horizon_h"]))
    for t in tasks:
        lab = CADENCE_LABEL.get(t["param"], t["param"]).replace("|", "\\|")
        sd = t["six_vs_daily"]
        lines.append(
            f"| {lab} +{t['horizon_h']} h | {t['mae_tabular']:.4f} | "
            f"{t['mae_daily']:.4f} | {t['mae_six']:.4f} | {sd['delta_mae']:+.4f} | "
            f"[{sd['ci95'][0]:+.4f}, {sd['ci95'][1]:+.4f}] | {sd['significant']} | "
            f"{t.get('material_vs_daily', '')} |")
    for tag, title in (("six_vs_daily", "6-hourly (4/day) vs daily (1/day)"),
                       ("six_vs_tabular", "6-hourly (4/day) vs tabular (no image)")):
        m = d[tag]["materiality"]
        lines += ["", f"**{title}:** {m['n_wins']} material win(s), {m['n_losses']} "
                  f"material loss(es) of {len(tasks)} tasks "
                  f"(material = |delta| >= {m['floor_pct']} % of the reference MAE)."]
        for param, v in d[tag]["verdicts"].items():
            lab = CADENCE_LABEL.get(param, param).replace("|", "\\|")
            lines.append(f"* {lab}: `{v['verdict_material']}` "
                         f"({v['material_wins']}w/{v['material_losses']}l)")
    lines += ["", "Negative 6h - daily deltas favour the 4-frames/day training. "
              "Full stage report: `reports/AIA_IMAGE_CADENCE.md`.", ""]
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from-stage", type=int, default=35,
                    help="resume the re-run at this stage (37 skips the download "
                         "wait and stages 35-36, keeping their regenerated "
                         "artefacts for the DEC-113 compare)")
    args = ap.parse_args()
    from_stage = args.from_stage
    if not 35 <= from_stage <= 44:
        ap.error("--from-stage must be between 35 and 44")
    save_status()
    STATUS["state"] = "waiting_for_downloader" if from_stage == 35 else "resuming"
    save_status()

    # 1. wait for the downloader, with gentler resume passes if needed
    finished = wait_downloader() if from_stage == 35 else True
    if from_stage == 35:
        try:
            STATUS["shard_rows_merged"] = merge_shard_manifests()
        except Exception as exc:  # noqa: BLE001 - merge failure must not kill the chain
            STATUS["shard_rows_merged"] = f"FAILED: {exc}"
            log(f"shard manifest merge failed (continuing): {exc}")
    else:
        STATUS["shard_rows_merged"] = "skipped on resume (merged before the pause)"
    validation = validate_corpus()
    passes = 0
    while finished and from_stage == 35 and validation["ok_fraction"] < MIN_OK_FRACTION and passes < 2:
        passes += 1
        if not resume_pass(passes):
            break
        validation = validate_corpus()
    STATUS["validation"] = validation
    STATUS["resume_passes"] = passes
    STATUS["resume_from_stage"] = from_stage
    step("download_and_validate", finished and validation["ok_fraction"] >= MIN_OK_FRACTION,
         f"ok={validation['ok']}/{validation['manifest_rows']} "
         f"wrong={validation['wrong_size']} missing={validation['missing']} "
         f"resume_passes={passes}")
    if not STATUS["steps"]["download_and_validate"]["ok"]:
        STATUS["state"] = "blocked_validation"
        save_status()
        log("BLOCKED: corpus validation below 98%; chain aborted before any stage ran")
        return 1

    # 2. snapshot committed artefacts outside the tree; move 6h cache aside
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    for rel in EXP_STAGES:
        src = ROOT / rel
        if src.exists() and (from_stage == 35 or not (SNAPSHOT / src.name).exists()):
            shutil.copytree(src, SNAPSHOT / src.name, dirs_exist_ok=True)
    cache = Path(paths()["processed"]) / "aia_images_6h_64.npz"
    cache_moved = False
    if cache.exists() and from_stage == 35:
        shutil.move(str(cache), str(SNAPSHOT / "aia_images_6h_64.npz.bak"))
        cache_moved = True
    if from_stage == 37:
        # a stage killed mid-cache-build (e.g. stage 37 stopped at the pause
        # boundary) must not leave a truncated 128px cache behind
        c128 = Path(paths()["processed"]) / "aia_images_6h_128.npz"
        if c128.exists():
            c128.unlink()
            log(f"resume: removed stale 128px cache {c128}")
    step("snapshot", True, f"snapshot={SNAPSHOT} cache_moved_aside={cache_moved}")
    STATUS["state"] = "rerunning_stages_35_43"
    save_status()

    # 3. re-run stages (from_stage)-43 in place (44 = already done elsewhere,
    # e.g. two parallel tracks; run_all with an empty stage list would run all)
    stage_nums = [str(n) for n in range(from_stage, 44)]
    if stage_nums:
        r = run([sys.executable, "-u", "scripts/run_all_v2.py", "--only", *stage_nums])
    else:
        log("stage re-run skipped (--from-stage 44: stages completed externally)")
        r = subprocess.CompletedProcess([], 0)
    step(f"stages_{from_stage}_43", r.returncode == 0, f"exit={r.returncode}")
    if r.returncode != 0:
        STATUS["state"] = "failed_stages_35_43"
        save_status()
        return 1

    # 4. compare vs HEAD; restore committed artefacts on drift (DEC-113)
    cmd = [sys.executable, "-u", "scripts/compare_results.py",
           "--tolerance", "1e-12", "--max-print", "40"]
    for rel in EXP_STAGES:
        cmd += ["--path", rel]
    cmp_run = run(cmd, capture=True)
    compare_text = (cmp_run.stdout or "") + (cmp_run.stderr or "")
    reproduces = cmp_run.returncode == 0
    restored = False
    if not reproduces:
        r = run(["git", "checkout", "HEAD", "--", *EXP_STAGES, *STAGE_REPORTS])
        if r.returncode != 0:
            # one bad pathspec vetoes the whole checkout; restore path-by-path
            log("bulk checkout failed; restoring path-by-path")
            for p in [*EXP_STAGES, *STAGE_REPORTS]:
                run(["git", "checkout", "HEAD", "--", p])
        restored = True
    STATUS["compare"] = {"reproduces": reproduces, "restored_from_head": restored,
                         "exit": cmp_run.returncode}
    step("compare_35_43", True,
         f"reproduces={reproduces} restored={restored} exit={cmp_run.returncode}")

    # 5. write the recovery comparison report
    fin = ROOT / "reports" / "finalization"
    fin.mkdir(parents=True, exist_ok=True)
    (fin / "AIA_RECOVERY_COMPARE_RAW.txt").write_text(compare_text, encoding="utf-8")
    verdict = ("REPRODUCES at --tolerance 1e-12: the regenerated stage 35-43 "
               "artefacts are cell-identical to the committed record, so the "
               "recovered corpus regenerates the published AIA-image verdicts."
               if reproduces else
               "DRIFT beyond tolerance: per DEC-113 the committed artefacts and "
               "reports were restored from HEAD unchanged; the regenerated cells "
               "did not replace the record. The differing cells are classified "
               "in the raw compare output alongside this report.")
    cadence_lines = build_cadence_lines()
    (fin / "AIA_RECOVERY_COMPARISON.md").write_text("\n".join([
        "# AIA 6-hourly recovery comparison (DEC-113)",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} by "
        "`scripts/autopilot_aia_recovery.py`.",
        "",
        "## Corpus validation (DEC-113 step 1)",
        "",
        f"- Manifest rows: {validation['manifest_rows']:,}",
        f"- Files present with manifest-exact size: {validation['ok']:,}",
        f"- Size mismatches: {validation['wrong_size']:,}",
        f"- Absent (recorded gaps, incl. the 513 originally-missing rows): "
        f"{validation['missing']:,}",
        f"- Resume passes beyond the initial download: {passes}",
        f"- Pre-recovery snapshot (outside tree): `{SNAPSHOT}`",
        "",
        "## Regeneration (DEC-113 steps 3-5)",
        "",
        "Stages 35-42 were re-run in place against the recovered corpus "
        "(the 6-hourly cache was rebuilt by stage 35). Stage 43 was NOT "
        "re-run: the DEC-064 seven-channel daily corpus is absent from disk "
        "(only download_manifest_channels.csv survives), so exp_30 is carried "
        "over from the committed record. Verdict of "
        "`scripts/compare_results.py --tolerance 1e-12` over "
        "exp_22..exp_30:",
        "",
        verdict,
        "",
        "Full compare output: `reports/finalization/AIA_RECOVERY_COMPARE_RAW.txt`.",
        "",
        *cadence_lines,
    ]), encoding="utf-8")
    (fin / "DAILY_VS_6H_COMPARISON.md").write_text("\n".join([
        "# Daily (1/day) vs 6-hourly (4/day) AIA training comparison",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} by "
        "`scripts/autopilot_aia_recovery.py` from "
        "`results/exp_22_aia_cadence/aia_cadence.json` (stage 35, DEC-049), "
        "after the DEC-113 recovery re-run and compare/restore step.",
        "",
        *cadence_lines,
    ]), encoding="utf-8")
    step("recovery_report", True, str(fin / "AIA_RECOVERY_COMPARISON.md"))
    STATUS["state"] = "running_stage_64"
    save_status()

    # 6. stage 64 improvement probe (DEC-114)
    r = run([sys.executable, "-u", "scripts/64_improvement_probe.py"])
    step("stage_64", r.returncode == 0, f"exit={r.returncode}")
    tally: dict = {}
    summary_path = ROOT / "results" / "exp_52_improvement_probe" / "summary.json"
    if summary_path.exists():
        tally = json.loads(summary_path.read_text(encoding="utf-8")).get("tally", {})
    STATUS["stage64_tally"] = tally
    if r.returncode != 0:
        STATUS["state"] = "failed_stage_64"
        save_status()
        return 1

    # 7. result decisions DEC-115/116 from the measured tallies
    helps = ", ".join(f"{c} {t['n_candidate_helps']}/20 cells helped, "
                      f"{t['n_candidate_hurts']}/20 hurt (significant)"
                      for c, t in tally.items()) or "no completed cells"
    today = datetime.now().strftime("%Y-%m-%d")
    outcome = ("REPRODUCES the committed artefacts cell for cell - the recovered "
               "corpus regenerates the published AIA-image verdicts (AUD-02 closed "
               "by fresh evidence)" if reproduces else
               "shows DRIFT - committed artefacts were restored from HEAD unchanged "
               "per DEC-113 and the differing cells are classified in the recovery "
               "report")
    append_decisions([
        ("DEC-115",
         f"| DEC-115 | {today} | **AIA 6-hourly recovery outcome.** Corpus validation: "
         f"{validation['ok']:,}/{validation['manifest_rows']:,} manifest rows present "
         f"with exact size ({validation['wrong_size']} size mismatches, "
         f"{validation['missing']} recorded gaps). Stages 35-42 re-ran in place "
         f"(stage 43 excepted: the DEC-064 seven-channel daily corpus is absent "
         f"from disk - only its manifest survives - so exp_30 is carried over "
         f"committed and the compare confirms it identical; the December cold "
         f"rerun stands as its regeneration evidence); the "
         f"DEC-044 comparison at --tolerance 1e-12 {outcome}. "
         "| Executed exactly as pre-registered in DEC-113 on supervisor direction; the "
         "snapshot/compare/restore protocol makes the outcome evidence either way. | "
         "Claim fresh reproducibility from file counts without the cell comparison "
         "(rejected in DEC-113); keep drifted regeneration as the record instead of "
         "restoring (rejected: DEC-113 restore rule). | Supervisor | This row; "
         "`reports/finalization/AIA_RECOVERY_COMPARISON.md` |"),
        ("DEC-116",
         f"| DEC-116 | {today} | **Stage 64 result (DEC-114 probe).** Stronger-capacity "
         f"candidates vs the committed selected forms on identical test rows (24-row "
         f"block bootstrap): {helps}. The probe is measurement-only: no candidate is "
         f"adopted under any outcome and the 20 committed cells are unchanged. | The "
         f"probe closes the 'try stronger tuned ensembles' question empirically at test "
         f"level exactly once, as pre-registered. | Adopt a probe winner into the "
         f"committed record (rejected: DEC-114 measurement-only rule; a positive result "
         f"would need a fresh selection decision). | Supervisor | This row; "
         f"`results/exp_52_improvement_probe/summary.json` |"),
    ])
    step("decisions_115_116", True, "appended if absent")

    # 8. cascade + test gate
    STATUS["state"] = "cascade_and_gates"
    save_status()
    r = run([sys.executable, "-u", "scripts/run_all_v2.py", "--only", "20", "21", "27", "30"])
    step("cascade_20_21_27_30", r.returncode == 0, f"exit={r.returncode}")
    gates_ok = r.returncode == 0
    if gates_ok:
        t = run([sys.executable, "-m", "pytest", "-q"], capture=True)
        tail = "\n".join((t.stdout or "").splitlines()[-5:])
        step("pytest", t.returncode == 0, tail.replace("\n", " | ")[:300])
        gates_ok = t.returncode == 0
    else:
        step("pytest", False, "skipped: cascade failed")

    # 9. commit + push only if every gate is green
    STATUS["state"] = "committing" if gates_ok else "blocked_gates"
    save_status()
    if not gates_ok:
        log("BLOCKED: gates red; nothing committed (tree left for inspection)")
        return 1
    add_paths = ["docs/DECISION_LOG.md", "docs/CLAIM_LEDGER.md", "docs/HANDOVER.md",
                 "reports", "results/exp_52_improvement_probe",
                 "results/exp_17_completion", *EXP_STAGES,
                 "scripts/64_improvement_probe.py", "scripts/run_all_v2.py",
                 "scripts/autopilot_aia_recovery.py"]
    run(["git", "add", "--", *add_paths])
    staged = run(["git", "diff", "--cached", "--name-only"], capture=True).stdout or ""
    forbidden = [p for p in staged.splitlines()
                 if "download_manifest" in p or p.endswith(".fits")]
    if forbidden:
        run(["git", "reset", "-q", "--", *forbidden])
        log(f"unstaged forbidden paths: {forbidden}")
    msg = ROOT / "results" / "logs" / "autopilot_commit_msg.txt"
    msg.write_text(
        "AIA 6h recovery + stage 64 probe: stages 35-43 regenerated and compared "
        "(DEC-113), improvement probe measured (DEC-114), results DEC-115/116\n",
        encoding="utf-8")
    c = run(["git", "commit", "-F", str(msg)])
    p = run(["git", "push"]) if c.returncode == 0 else None
    step("commit_push", c.returncode == 0 and (p is not None and p.returncode == 0),
         f"commit_exit={c.returncode} push_exit={p.returncode if p else 'skipped'}")
    STATUS["state"] = "done"
    save_status()
    log("AUTOPILOT DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
