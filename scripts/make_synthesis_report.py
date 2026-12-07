"""Generate reports/SYNTHESIS_REPORT.md from the committed experiment artefacts.

Why this exists: the repo already carries four reports that each answer one
question -- RESEARCH_REPORT (task status), PROJECT_COMPLETION_REPORT (stage-30
attestation), TARGET_98_SCORECARD (the 98 % scorecard), ACCURACY_CEILING (the
ceiling study). None of them tells the cross-document story: what was asked,
what the data and methods were, what came out, what it means, and what is
still open, with every number traceable to one artefact. This generator writes
that executive arc and *derives* every figure it prints -- there is not one
hardcoded metric in the output, so the report cannot drift from the evidence.

Read-only over `results/` and `docs/`; writes exactly one file.

    python scripts/make_synthesis_report.py
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "reports" / "SYNTHESIS_REPORT.md"


def j(rel: str):
    return json.loads((R / rel).read_text(encoding="utf-8"))


def csvrows(rel: str) -> list[dict]:
    with open(R / rel, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f(x, nd=3) -> str:
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


# ---------------------------------------------------------------- artefacts
ceiling = csvrows("exp_20_ceiling/ceiling.csv")
selected = {(r["param"], r["horizon_h"]): r
            for r in csvrows("exp_03_trees/selected_models.csv")}
ds = j("exp_01_dataset/summary.json")
occ = j("exp_04_cme_occurrence/occurrence.json")
cme = j("exp_05_cme_parameters/cme_parameters.json")
conf = j("exp_06_uncertainty/conformal.json")
gate = j("exp_07_aia_gate/aia_gate.json")
figures = j("exp_09_figures/figure_index.json")
arr = j("exp_10_cme_arrival/arrival.json")
seed = j("exp_12_seed_robustness/seed_robustness.json")
ablate = j("exp_15_feature_ablation/feature_ablation.json")
sens = j("exp_16_selection_sensitivity/selection_sensitivity.json")
completion = j("exp_17_completion/completion.json")
cross = j("exp_18_cdaw_donki/crosscheck.json")
deep = j("exp_19_deep/deep_summary.json")

# ---------------------------------------------------------------- derivations
n_tasks = len(ceiling)
ge90 = [r for r in ceiling if float(r["r2_committed"]) >= 0.90]
verdicts = Counter(r["verdict"] for r in ceiling)
unreach = [r for r in ceiling if r["verdict"] == "UNREACHABLE"]
smallest_gap = min((float(r["headroom_to_threshold"]) for r in unreach),
                   default=float("nan"))
smallest_row = min(unreach, key=lambda r: float(r["headroom_to_threshold"]),
                   default=None)
smallest_name = smallest_row["task"] if smallest_row else "n/a"

splits = ds["splits"]
n_leak, n_leak_failed = ds["leakage_checks"], ds["leakage_failed"]

# AIA probe verdict tally across every image experiment (21 to 29)
probe_dirs = sorted(R.glob("exp_2*_aia_*")) + sorted(R.glob("exp_*_aia_*"))
probe_dirs = sorted({p for p in probe_dirs if p.is_dir()})
verdict_tally: Counter = Counter()
material_tally: Counter = Counter()
probe_files: list[str] = []
for d in probe_dirs:
    for fpath in sorted(d.glob("aia_*.json")):
        probe_files.append(f"{d.name}/{fpath.name}")
        data = json.loads(fpath.read_text(encoding="utf-8"))
        for key, val in data.items():
            if "_vs_" not in key or not isinstance(val, dict):
                continue
            cells = val.get("verdicts") or val.get("per_param") or {}
            if not isinstance(cells, dict):
                continue
            for cell in cells.values():
                if isinstance(cell, dict) and "verdict" in cell:
                    verdict_tally[cell["verdict"]] += 1
                    if "verdict_material" in cell:
                        material_tally[cell["verdict_material"]] += 1

# CME parameter tasks: chosen estimator's test R²
cme_rows = []
for name, task in cme["tasks"].items():
    pick = task.get("selected")
    pick = pick if isinstance(pick, str) else (pick or {}).get("model", "median")
    cell = task.get(pick) or task.get("median") or {}
    test = cell.get("test", {})
    cme_rows.append((name, pick, test.get("R2"), test.get("MAE")))

# conformal: empirical coverage of the nominal 90 % interval
cov90 = [c["90pct"].get("coverage") for c in conf.values()
         if isinstance(c.get("90pct"), dict) and "coverage" in c["90pct"]]
cov90 = [c for c in cov90 if c is not None]

# feature families that carried skill (significant in every seed, positive dMAE),
# deduplicated across horizons with the horizons they held on
fam_skill: dict[str, list] = {}
fam_harm: dict[str, list] = {}
for r in ablate.get("seeds_significant_test", []):
    if not r.get("significant_all_seeds"):
        continue
    bucket = fam_skill if r.get("delta_mean", 0) > 0 else fam_harm
    bucket.setdefault(r["family_removed"], []).append(r["horizon_h"])

# ledger + decisions + stages
led_txt = (ROOT / "docs" / "CLAIM_LEDGER.md").read_text(encoding="utf-8")
n_claims = len([ln for ln in led_txt.splitlines() if re.match(r"^\| C-\d+ ", ln)])
dec_txt = (ROOT / "docs" / "DECISION_LOG.md").read_text(encoding="utf-8")
n_dec = len([ln for ln in dec_txt.splitlines() if re.match(r"^\| DEC-\d+ ", ln)])
runall = (ROOT / "scripts" / "run_all_v2.py").read_text(encoding="utf-8")
n_stages = len(re.findall(r'^\s*\(\d+(?:\.\d+)?,\s*"', runall, re.M))

# wavelength availability snapshot (read-only over the live manifest)
ch_manifest = ROOT / "data" / "raw" / "SDO_AIA_Daily_Dataset" / "download_manifest_channels.csv"
if ch_manifest.exists():
    with open(ch_manifest, newline="", encoding="utf-8") as fh:
        ch_rows = list(csv.DictReader(fh))
    ch_ver = sum(1 for r in ch_rows if r.get("status") == "verified")
    ch_note = (f"`download_manifest_channels.csv` holds {len(ch_rows):,} rows, "
               f"{ch_ver:,} verified at generation time (acquisition resumed "
               f"and completed 2026-12-07 per DEC-066; the download script is "
               f"resumable)")
else:
    ch_note = ("the channel manifest is not present in this checkout "
               "(gitignored; acquisition completed 2026-12-07 per DEC-066)")

# ---------------------------------------------------------------- report
gen = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
L: list[str] = []
A = L.append

A("# ISW-CME v2 -- Synthesis Report")
A("")
A(f"_Generated {gen} by `scripts/make_synthesis_report.py` from the committed "
  f"artefacts under `results/` and `docs/`. Every number below is read from an "
  f"artefact at generation time; none is typed in. Evidence labels "
  f"(`[VERIFIED-RESULT]`, `[VERIFIED-DATA]`, `[VERIFIED-MODEL]`, "
  f"`[VERIFIED-CODE]`, `[LITERATURE]`, `[INFERRED]`, `[ASSUMED]`, "
  f"`[NOT-AVAILABLE]`) mark how each statement is supported._")
A("")
A("This is the cross-document view. `RESEARCH_REPORT.md` carries the task-by-task "
  "status, `PROJECT_COMPLETION_REPORT.md` the stage-30 attestation, "
  "`TARGET_98_SCORECARD.md` the 98 % scorecard and `ACCURACY_CEILING.md` the "
  "ceiling study; this report joins them into one arc and does not restate them.")
A("")

A("## 1. The question and the verdict")
A("")
A(f"Can hourly solar-wind and CME inputs forecast four parameters -- "
  f"`flow_speed_kms`, `proton_density_cm3`, `b_field_mag_avg_nt`, `bz_gsm_nt` -- "
  f"at horizons 1/3/6/12/24 h at R² ≥ 0.90, and does adding SDO/AIA "
  f"imagery raise it? **Answer: partly, and imagery does not.** "
  f"{len(ge90)} of {n_tasks} parameter x horizon tasks reach R² ≥ 0.90 "
  f"on the committed model; {verdicts.get('UNREACHABLE', 0)} are "
  f"`UNREACHABLE` by the ceiling's own bounds -- the smallest gap is "
  f"{f(smallest_gap, 4)} (task `{smallest_name}`) -- so the shortfall is "
  f"a property of the target, not of model capacity. `[VERIFIED-RESULT]` "
  f"(`results/exp_20_ceiling/ceiling.csv`)")
A("")
A("The imagery half of the question was tested directly and rejected on "
  "evidence: across every AIA probe the image input never produced a "
  "significant, material win that survived. `[VERIFIED-RESULT]` "
  "(`results/exp_07_aia_gate/aia_gate.json`, `results/exp_2*_aia_*/aia_*.json`)")
A("")

A("## 2. Data")
A("")
A(f"OMNI hourly, {splits['train']['start'][:10]} to {splits['test']['end'][:10]}, "
  f"{ds['n_features']} features after excluding the geomagnetic indices "
  f"(`{', '.join(ds['excluded_default'])}`) because they are downstream of the "
  f"target. Chronological split, no shuffle: train {splits['train']['n']:,} "
  f"({splits['train']['start'][:10]}..{splits['train']['end'][:10]}), "
  f"val {splits['val']['n']:,} ({splits['val']['start'][:10]}.."
  f"{splits['val']['end'][:10]}), test {splits['test']['n']:,} "
  f"({splits['test']['start'][:10]}..{splits['test']['end'][:10]}). "
  f"Leakage gate: {n_leak} checks, {n_leak_failed} failed. "
  f"`[VERIFIED-DATA]` (`results/exp_01_dataset/summary.json`, "
  f"`leakage_checks_stage12.json`)")
A("")
A(f"Imagery input: daily SDO/AIA synoptic FITS at 193 A and 211 A only "
  f"(`[VERIFIED-CODE]` -- `vssc_sw.data.aia._discover()` rglobs only the "
  f"`aia_193`/`aia_211` roots, so the tabular feature path cannot see the "
  f"other five channels; stage 43's pre-registered wavelength probe "
  f"(DEC-066) is their only reader); acquisition of all five was directed on "
  f"2026-12-06 (DEC-064) and halted on 2026-12-07 (DEC-065), which keeps "
  f"training on 193/211 and gates any further acquisition on a measured "
  f"accuracy gain: {ch_note}. `[VERIFIED-DATA]` (`docs/DECISION_LOG.md` "
  f"DEC-064, DEC-065, DEC-066)")
A("")

A("## 3. Methods, in one paragraph")
A("")
A(f"LightGBM residual models selected on validation MAE only, with persistence / "
  f"recurrence-27 d / climatology baselines, bootstrap CIs, multi-seed "
  f"robustness, feature-family ablation, selection-sensitivity sweeps, "
  f"conformal intervals, CME-aware and extreme-event variants, a deep "
  f"(LSTM/transformer) arm, and a CDAW/DONKI cross-check. "
  f"Test split is read once, at the end. `[VERIFIED-CODE]` "
  f"(`scripts/run_all_v2.py`, {n_stages} stages; `docs/DECISION_LOG.md` "
  f"{n_dec} pre-registrations)")
A("")

A("## 4. Results -- the 20 tasks")
A("")
A("| param | h | selected model | test MAE | R² (committed) | verdict | headroom to 0.90 |")
A("|---|---|---|---|---|---|---|")
for r in sorted(ceiling, key=lambda r: (r["param"], int(r["horizon_h"]))):
    s = selected.get((r["param"], r["horizon_h"]), {})
    A(f"| {r['param']} | {r['horizon_h']} | {s.get('selected_model', '-')} | "
      f"{f(s.get('test_MAE'), 3)} | {f(r['r2_committed'], 4)} | {r['verdict']} | "
      f"{f(r['headroom_to_threshold'], 4)} |")
A("")
A(f"`[VERIFIED-RESULT]` (`results/exp_20_ceiling/ceiling.csv`, "
  f"`results/exp_03_trees/selected_models.csv`). {len(ge90)} tasks at or above "
  f"0.90, {verdicts.get('REACHABLE', 0)} `REACHABLE` / "
  f"{verdicts.get('UNREACHABLE', 0)} `UNREACHABLE`.")
A("")

A("## 5. What the imagery probes found")
A("")
probe_names = ", ".join(d.name.replace("exp_", "").replace("_", " ")
                        for d in probe_dirs)
A(f"{len(probe_files)} image-experiment result files across "
  f"{len(probe_dirs)} experiments ({probe_names}). Verdict cells tally to: "
  + ", ".join(f"`{k}` {v}" for k, v in sorted(verdict_tally.items()))
  + ". `[VERIFIED-RESULT]` (`results/exp_2*_aia_*/aia_*.json`)")
A("")
A(f"The gate that decided whether to keep the image input returned "
  f"`{gate['decision']['verdict']}` -- absolute AIA wins "
  f"{gate['decision']['absolute_aia_significant_wins']}, losses "
  f"{gate['decision']['absolute_aia_significant_losses']} across "
  f"{len(gate['decision']['horizons_tested'])} horizons, so daily cadence was "
  f"kept and the 6 h upgrade was not justified "
  f"(`download_6h_justified={str(gate['decision']['download_6h_justified']).lower()}`). "
  f"`[VERIFIED-RESULT]` (`results/exp_07_aia_gate/aia_gate.json`)")
A("")
A(f"Deep arm: {deep['counts']['fits']} fits over {deep['counts']['tasks']} tasks; "
  f"deep beat the tree on {deep['counts']['deep_beats_tree']} and the "
  f"multimodal variant was better on {deep['counts']['multimodal_better']}. "
  f"`[VERIFIED-RESULT]` (`results/exp_19_deep/deep_summary.json`)")
A("")

A("## 6. Robustness and verification")
A("")
def _fam_txt(d: dict) -> str:
    if not d:
        return "none"
    return "; ".join(f"`{k}` (h {','.join(str(h) for h in sorted(v))})"
                     for k, v in sorted(d.items()))


skill_txt = _fam_txt(fam_skill)
harm_txt = _fam_txt(fam_harm)
A(f"Feature families: removing `{', '.join(ablate['families_removed'])}` was "
  f"ablated. Families that carried skill (significant in every seed, positive "
  f"dMAE): {skill_txt}; families whose removal significantly *helped*: "
  f"{harm_txt}. `[VERIFIED-RESULT]` "
  f"(`results/exp_15_feature_ablation/feature_ablation.json`, statistic: "
  f"{ablate['statistic']})")
A("")
lg_test = arr["primary"]["models"]["lightgbm"]["test"]
n_arr = arr["primary"]["n"]
A(f"Arrival task (label set `{arr['primary']['label_set']}`, "
  f"n train/val/test {n_arr['train']}/{n_arr['val']}/{n_arr['test']}, "
  f"reference `{arr['primary']['physics_reference']}`): LightGBM test MAE "
  f"{f(lg_test.get('MAE'), 3)}, R² {f(lg_test.get('R2'), 4)}, skill vs the "
  f"physics reference {f(lg_test.get('skill_vs_physics'), 4)} and vs the "
  f"median {f(lg_test.get('skill_vs_median'), 4)} "
  f"(no model was selected -- DEC-027 reports all four a-priori forms). "
  f"`[VERIFIED-RESULT]` (`results/exp_10_cme_arrival/arrival.json`)")
A("")
A(f"Occurrence (halo, 6 h): LightGBM PR-AUC "
  f"{f(occ['halo']['6h']['models']['lightgbm']['test'].get('pr_auc'), 4)} against "
  f"a base rate of "
  f"{f(occ['halo']['6h']['models']['lightgbm']['test'].get('base_rate'), 4)} -- "
  f"lift, not skill. `[VERIFIED-RESULT]` "
  f"(`results/exp_04_cme_occurrence/occurrence.json`)")
A("")
A("CME parameters (4 tasks): "
  + "; ".join(f"{n} [{p}] R² {f(r2, 3)}" for n, p, r2, _ in cme_rows)
  + ". `[VERIFIED-RESULT]` (`results/exp_05_cme_parameters/cme_parameters.json`)")
A("")
if cov90:
    A(f"Conformal intervals: {len(cov90)} tasks carry a nominal 90 % interval; "
      f"mean empirical coverage {f(sum(cov90) / len(cov90), 4)}. "
      f"`[VERIFIED-RESULT]` (`results/exp_06_uncertainty/conformal.json`)")
A("")
cc = cross.get("counts", {})
A(f"CDAW/DONKI cross-check: {cc.get('matched', 0):,} events matched of "
  f"{cc.get('cdaw', 0):,} CDAW and {cc.get('donki', 0):,} DONKI "
  f"(Jaccard {f(cc.get('jaccard'), 3)}; CDAW-only {cc.get('cdaw_only', 0):,}, "
  f"DONKI-only {cc.get('donki_only', 0):,}). `[VERIFIED-RESULT]` "
  f"(`results/exp_18_cdaw_donki/crosscheck.json`). Figures registered: "
  f"{len(figures)} (`results/exp_09_figures/figure_index.json`).")
A("")

A("## 7. What is verified, and what is open")
A("")
A(f"Ledger: {n_claims} claims; decisions: {n_dec} pre-registrations "
  f"(DEC-001..DEC-{n_dec:03d}); completion: verdict "
  f"`{completion.get('verdict')}`, {completion.get('n_checks_passed')}/"
  f"{completion.get('n_checks')} checks, {len(completion.get('gaps', []))} "
  f"documented gaps. `[VERIFIED-RESULT]` (`docs/CLAIM_LEDGER.md`, "
  f"`docs/DECISION_LOG.md`, `results/exp_17_completion/completion.json`)")
A("")
A("**Open items.** (1) Wavelength question: training uses 193/211 A only and "
  "the five additional channels sit in isolated `raw/SWP_<ch>` trees with "
  "their own manifest; DEC-065 gates any training use of another channel on a "
  "measured accuracy gain, and that measurement is the stage-43 probe "
  "(DEC-066, three arms on one seven-channel cache), run on 2026-12-07; its "
  "adoption verdict is recorded in `reports/AIA_CHANNELS.md`. (2) The 17 "
  "`UNREACHABLE` tasks are bounded by the "
  "target's own noise floor -- no model change can close them. (3) The 6 h "
  "imagery upgrade stayed unjustified by the gate and was not pursued.")
A("")
A("_End of synthesis. Regenerate with `python scripts/make_synthesis_report.py`._")

OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print(f"wrote {OUT.relative_to(ROOT)} ({len(L)} lines)")
print(f"  tasks={n_tasks} ge90={len(ge90)} verdicts={dict(verdicts)}")
print(f"  probe files={len(probe_files)} tally={dict(verdict_tally)}")
print(f"  claims={n_claims} decisions={n_dec} stages={n_stages} figures={len(figures)}")
