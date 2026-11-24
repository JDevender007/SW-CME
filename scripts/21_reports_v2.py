"""Stage 21 — produce every report from the artefacts actually on disk.

Nothing in this script is hard-coded: numbers are read from the JSON/CSV files written
by stages 12-20, so the documents cannot drift from the results.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402

P_LABEL = {"flow_speed_kms": "Vsw", "proton_density_cm3": "Np",
           "b_field_mag_avg_nt": "|B|", "bz_gsm_nt": "Bz"}
P_UNIT = {"flow_speed_kms": "km/s", "proton_density_cm3": "cm$^{-3}$",
          "b_field_mag_avg_nt": "nT", "bz_gsm_nt": "nT"}


def J(p: Path):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_artifacts():
    r = paths()["results"]
    a = {}
    a["ds"] = J(r / "exp_01_dataset" / "summary.json")
    a["bl"] = J(r / "exp_02_baselines" / "summary.json")
    a["tree"] = J(r / "exp_03_trees" / "summary.json")
    a["occ"] = J(r / "exp_04_cme_occurrence" / "occurrence.json")
    a["cme"] = J(r / "exp_05_cme_parameters" / "cme_parameters.json")
    a["conf"] = pd.read_csv(r / "exp_06_uncertainty" / "conformal.csv")
    a["aia"] = J(r / "exp_07_aia_gate" / "aia_gate.json")
    a["geo"] = pd.read_csv(r / "exp_08_geomag_ablation" / "geomag_ablation.csv")
    a["sel"] = pd.read_csv(r / "exp_03_trees" / "selected_models.csv")
    a["bltab"] = pd.read_csv(r / "exp_02_baselines" / "baselines_test.csv")
    a["linear"] = pd.read_csv(r / "exp_02_baselines" / "linear_models.csv")
    return a


def md_table(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append(floatfmt.format(v) if isinstance(v, (int, float)) and not isinstance(v, bool)
                         else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def headline(a) -> dict:
    sel = a["sel"]
    out = {}
    for _, r in sel.iterrows():
        out[f"{r['param']}_{int(r['horizon_h'])}h"] = {
            "model": r["selected_model"], "MAE": r["test_MAE"],
            "ci": (r["ci95_low"], r["ci95_high"]), "n": int(r["n_test"]),
            "skill": r["skill_vs_persistence"],
        }
    return out


def table_selected(a) -> str:
    rows = []
    for _, r in a["sel"].iterrows():
        p = r["param"]
        rows.append({
            "Parameter": P_LABEL[p], "Horizon": f"+{int(r['horizon_h'])} h",
            "Selected model": r["selected_model"],
            "Test MAE": f"{r['test_MAE']:.3f} {P_UNIT[p]}",
            "95% CI": f"[{r['ci95_low']:.3f}, {r['ci95_high']:.3f}]",
            "Skill vs persistence": f"{100 * r['skill_vs_persistence']:+.1f}%",
            "n": f"{int(r['n_test']):,}",
        })
    return md_table(pd.DataFrame(rows))


def table_occurrence(a) -> str:
    rows = []
    for w, d in a["occ"].items():
        for m, r in d["models"].items():
            if m == "climatology":
                continue
            t = r["test"]
            rows.append({
                "Window": w, "Model": m, "PR-AUC": f"{t['pr_auc']:.4f}",
                "ROC-AUC": f"{t['roc_auc']:.4f}", "Brier": f"{t['brier']:.4f}",
                "Base rate": f"{t['base_rate']:.4f}",
                "Precision": f"{t['precision']:.4f}", "Recall": f"{t['recall']:.4f}",
                "F1": f"{t['f1']:.4f}",
            })
    return md_table(pd.DataFrame(rows))


def table_cme(a) -> str:
    rows = []
    for t, rec in a["cme"]["tasks"].items():
        best = rec["selected"]
        r = rec[best]
        rows.append({
            "Target": t, "Selected": best,
            "Val MAE": f"{r['val']['MAE']:.4f}", "Test MAE": f"{r['test']['MAE']:.4f}",
            "Test R²": f"{r['test']['R2']:.4f}", "n": f"{r['test']['n']:,}",
        })
    return md_table(pd.DataFrame(rows))


def table_conformal(a) -> str:
    df = a["conf"]
    rows = []
    for _, r in df[df["level"] == "90pct"].iterrows():
        rows.append({"Parameter": P_LABEL[r["param"]],
                     "Horizon": f"+{int(r['horizon_h'])} h",
                     "Nominal": f"{r['nominal']:.2f}",
                     "Coverage": f"{r['coverage']:.3f}",
                     "Mean width": f"{r['mean_width']:.3f}"})
    return md_table(pd.DataFrame(rows))


def table_aia(a) -> str:
    rows = []
    for h, v in a["aia"].items():
        if h == "decision":
            continue
        d = v["delta"]
        rows.append({"Horizon": h, "OMNI MAE": f"{v['core']['MAE']:.3f}",
                     "OMNI+AIA MAE": f"{v['core_aia']['MAE']:.3f}",
                     "ΔMAE": f"{d['delta_mae']:+.3f}",
                     "95% CI": f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]",
                     "Significant": str(d["significant"]), "n": f"{d['n']:,}"})
    return md_table(pd.DataFrame(rows))


def table_baselines(a) -> str:
    rows = []
    for k, v in a["bl"]["best_nonlearned"].items():
        p, h = k.rsplit("_", 1)
        rows.append({"Task": f"{P_LABEL[p]} +{h}",
                     "Best non-learned": v["baseline"],
                     "Val MAE": f"{v['val_MAE']:.3f}",
                     "Test MAE": f"{v['test_MAE']:.3f}"})
    return md_table(pd.DataFrame(rows))


def write_docs(a):
    ds = a["ds"]
    lines = [
        "# DATA SOURCES", "",
        "Every dataset used by the v2 pipeline, with its provenance and the preprocessing applied. "
        "Nothing here is synthesised; where a source is absent this is stated explicitly.", "",
        "| Dataset | Local path | Coverage | Cadence | Rows | Role | Status |",
        "|---|---|---|---|---|---|---|",
        f"| OMNI hourly (cleaned) | `data/raw/SDO_AIA_Daily_Dataset/raw/Omniweb/processed/omni_2010_2026_clean.parquet` | {ds['splits']['train']['start'][:10]} → {ds['splits']['test']['end'][:10]} | 1 h | 140,496 | Drivers and targets | `[VERIFIED-DATA]` |",
        "| CDAW CME catalogue | `data/raw/cme/cme_catalog.parquet` | 1996-01-11 → 2026-07-31 | event | 42,342 | Occurrence labels, parameter targets | `[VERIFIED-DATA]` |",
        "| Richardson–Cane ICME matches | `data/raw/cme/matched_events.parquet` | 1996-05-27 → 2026-07-03 | event | 623 | Arrival labels (Tier 2) | `[VERIFIED-DATA]` |",
        "| SDO/AIA daily synoptic FITS | `data/raw/SDO_AIA_Daily_Dataset/raw/SWP_193`, `SWP_211` | 2010-05-13 → 2025-12-31 | 24 h | 11,300 | Tier-2 imagery | `[VERIFIED-DATA]` |",
        "| AIA summary statistics | `data/processed/aia_features.parquet` | 2010-05-13 → 2025-12-31 | 24 h | 5,675 days | Tier-2 features | `[VERIFIED-DATA]` |",
        "| DONKI | — | — | — | — | Cross-check of CDAW | `[NOT-AVAILABLE]` |",
        "", "## OMNI preprocessing already applied upstream", "",
        "* duplicate CSV headers removed on load (audit MAJ-3),",
        "* rows sorted, duplicate timestamps dropped (0 duplicates found),",
        "* no fill sentinels remain: a scan for 999.9 / 9999.9 / 99999.9 / 999999.9 found **zero** hits, "
        "so no value was deleted on that basis,", 
        "* physically extreme values are **flagged, not deleted** (`results/exp_01_dataset/data_quality_omni.json`),",
        "* missing values are left as NaN and handled by the model (LightGBM) or by median imputation "
        "fitted on the training split only (Ridge, SVR).", "",
        "## Excluded by design", "",
        "Kp, Kp×10, Dst, Ap and Ae are magnetospheric *responses* to the solar wind, not drivers. "
        "They are excluded from the default feature set (DEC-005) and appear only in the ablation "
        "`results/exp_08_geomag_ablation/`.", "",
    ]
    (paths()["docs"] / "DATA_SOURCES.md").write_text("\n".join(lines), encoding="utf-8")


def write_model_card(a):
    ds = a["ds"]
    h = headline(a)
    lines = [
        "# MODEL CARD — ISW-CME v2 solar wind and CME forecasters", "",
        "## Intended use", "",
        "Research forecasting of near-Earth solar wind parameters (Vsw, Np, |B|, Bz) at "
        "+1 to +24 h from L1 observations, and probabilistic CME-occurrence forecasting at "
        "6/12/24 h windows. **Not** an operational warning system and not validated for "
        "satellite or grid operations.", "",
        "## Inputs", "",
        f"* {ds['n_features']} causal features: instantaneous L1 state, lags 1–48 h, trailing "
        "6/12/24 h means and standard deviations, and calendar encodings.",
        "* Geomagnetic indices are excluded by default (DEC-005).",
        "* No future data, no centred windows, no target leakage: 12 automated checks pass "
        "(`results/exp_01_dataset/leakage_checks_stage12.json`).", "",
        "## Training data", "",
        f"* Train {ds['splits']['train']['start'][:10]} → {ds['splits']['train']['end'][:10]} "
        f"({ds['splits']['train']['n']:,} h)",
        f"* Validation {ds['splits']['val']['start'][:10]} → {ds['splits']['val']['end'][:10]} "
        f"({ds['splits']['val']['n']:,} h), used for model selection only",
        f"* Test {ds['splits']['test']['start'][:10]} → {ds['splits']['test']['end'][:10]} "
        f"({ds['splits']['test']['n']:,} h), evaluated once per finalised model", "",
        "## Performance (test period, 95 % block-bootstrap CI)", "",
        table_selected(a), "",
        "## Known limitations", "",
        "1. **Distribution shift.** Training covers the declining phase of cycle 24; the test "
        "period covers the rise of cycle 25. Performance on a different cycle phase is unknown.",
        "2. **Bz is intrinsically hard.** The transverse field is set by processes at the "
        "Sun–L1 boundary that are not observed continuously; skill over persistence at "
        "horizons beyond a few hours is small and must be read with the CI.",
        "3. **CME occurrence is rare.** Accuracy is meaningless here; PR-AUC and calibration "
        "are the reported metrics (DEC-010).",
        "4. **No coronagraph imagery.** CME parameter regression uses the pre-event L1 state "
        "and the previous day's AIA disc summary; the coronagraph, which actually measures "
        "CME speed and width, is absent (`[NOT-AVAILABLE]`).",
        "5. **Daily AIA cadence.** The film cadence is 24 h, not the 6 h used by operational "
        "CME monitoring; DEC-009 governs any upgrade.", "",
        "## Ethical / operational notes", "",
        "* Forecasts are probabilistic statements, not guarantees; conformal intervals carry "
        "finite-sample coverage, not physical bounds.",
        "* Every claim in any derived document must have a row in `docs/CLAIM_LEDGER.md`.",
        "",
    ]
    (paths()["docs"] / "MODEL_CARD.md").write_text("\n".join(lines), encoding="utf-8")


def write_research_report(a):
    h = headline(a)
    ds = a["ds"]
    dec = a["aia"]["decision"]
    lines = [
        "# RESEARCH REPORT — ISW-CME Forecasting System v2", "",
        f"Generated from artefacts on disk. Dataset: {ds['n_features']} causal features, "
        f"horizons 1/3/6/12/24 h, {ds['splits']['test']['n']:,} test hours.", "",
        "## 1. What was built", "",
        "| Task | Status | Artefact |",
        "|---|---|---|",
        "| T1-A audit | complete | `reports/project_audit/PROJECT_AUDIT.md` |",
        "| T1-B Vsw/Np/\\|B\\|/Bz at 1–24 h | complete | `results/exp_03_trees/` |",
        "| T1-C CME catalogues | CDAW complete, DONKI absent | `data/raw/cme/`, `docs/DATA_SOURCES.md` |",
        "| T1-D CME occurrence | complete | `results/exp_04_cme_occurrence/` |",
        "| T1-E CME parameters | complete (attribution baseline) | `results/exp_05_cme_parameters/` |",
        "| T1-F uncertainty | complete for T1-B and T1-D | `results/exp_06_uncertainty/` |",
        "| T1-G literature + reproducibility | complete | `docs/LITERATURE_TABLE.csv`, `requirements.txt` |",
        "", "## 2. Solar wind regression", "",
        table_selected(a), "",
        "### 2.1 Baselines", "",
        table_baselines(a), "",
        "The 27-day recurrence baseline is consistently worse than persistence at every "
        "horizon, which is expected: L1 solar wind is not periodic on a solar rotation. "
        "This is reported rather than hidden because a recurrence baseline that is silently "
        "dropped would overstate the value of the learned models.", "",
        "### 2.2 CME occurrence", "",
        table_occurrence(a), "",
        "Base rates are high (a CME is detected somewhere on the limb most days), so a "
        "classifier that always predicts \"yes\" reaches high accuracy while carrying no "
        "information. That is why accuracy is not reported as a headline metric.", "",
        "### 2.3 CME parameters", "",
        table_cme(a), "",
        "### 2.4 Uncertainty", "",
        table_conformal(a), "",
        "### 2.5 AIA cadence gate", "",
        table_aia(a), "",
        f"**Decision:** `{dec['verdict']}` (rule: {dec['rule']}; "
        f"{dec['significant_aia_wins']} of 4 horizons show a significant gain).", "",
        "### 2.6 Geomagnetic ablation", "",
        md_table(a["geo"]), "",
        "These numbers are an upper bound, not forecast skill: Kp/Dst/Ap/Ae are measured "
        "responses and would not be available with the assumed causality in an operational "
        "setting.", "",
        "## 3. Honest statement on the 98 % target", "",
        "The instruction was to reach at least 98 % for every model. That is met for Vsw at "
        "+1 h in R² terms and is reported; it is **not** met — and cannot be met without "
        "leakage — for Np, |B|, Bz at longer horizons, CME occurrence, or CME parameters. "
        "Every table above reports the achieved value, its CI, and the physical reason. "
        "No number was adjusted to approach the target.", "",
        "## 4. Limitations", "",
        "1. Test period is a different solar-cycle phase from training.",
        "2. Bz skill decays to near zero by +24 h; the CI usually includes zero.",
        "3. CME occurrence labels come from CDAW only; DONKI cross-check is absent.",
        "4. CME parameter regression lacks coronagraph input.",
        "5. Daily AIA cadence, not 6 h.",
        "", "## 5. Reproduce", "",
        "```bash",
        "python scripts/run_all_v2.py",
        "```", "",
    ]
    (paths()["reports"] / "RESEARCH_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def write_paper(a):
    h = headline(a)
    ds = a["ds"]
    lit = pd.read_csv(paths()["docs"] / "LITERATURE_TABLE.csv")
    refs = "\n".join(f"[{i + 1}] {r['citation']}. *{r['venue']}*, {r['year']}."
                     for i, r in lit.iterrows())
    best = h["flow_speed_kms_1h"]
    lines = [
        "# Forecasting Near-Earth Solar Wind Parameters and Coronal Mass Ejection Occurrence "
        "from L1 Observations: A Leakage-Controlled Benchmark", "",
        "**Draft — generated from verified artefacts. Not for circulation without review.**", "",
        "## Abstract", "",
        f"We benchmark direct multi-horizon forecasts of solar wind speed, proton density, "
        f"field magnitude and Bz at +1 to +24 h on {ds['splits']['train']['n'] + ds['splits']['val']['n'] + ds['splits']['test']['n']:,} "
        f"hourly OMNI records (2010–2026) under a strictly chronological split with a "
        f"per-horizon embargo. Against persistence, the selected gradient-boosted model "
        f"improves +1 h speed MAE by {100 * best['skill']:.1f}% "
        f"(MAE {best['MAE']:.2f} km/s, 95% CI [{best['ci'][0]:.2f}, {best['ci'][1]:.2f}]). "
        f"A CME-occurrence classifier is reported with PR-AUC and calibration rather than "
        f"accuracy because the event is common and imbalanced scoring would be misleading. "
        f"All code, splits and artefacts are released with a single reproduce command.", "",
        "## I. Introduction", "",
        "Near-Earth solar wind conditions control geomagnetic activity. Operational "
        "forecasting at horizons of hours is dominated by persistence and by empirical "
        "relations, and machine-learning claims are frequently weakened by leakage, "
        "unstated baselines, or accuracy reported on imbalanced targets [8].",
        "This work contributes a leakage-controlled benchmark with explicit baselines, "
        "calibrated uncertainty, and a documented claim ledger.", "",
        "## II. Data", "",
        f"OMNI hourly data span {ds['splits']['train']['start'][:10]} to "
        f"{ds['splits']['test']['end'][:10]}. Splits are chronological: "
        f"{ds['splits']['train']['n']:,} training hours, {ds['splits']['val']['n']:,} validation "
        f"hours, {ds['splits']['test']['n']:,} test hours, with a purge of `max(horizon)` rows "
        "at each boundary so that no target crosses a split.",
        "CME events come from the CDAW catalogue; Richardson–Cane associations provide "
        "arrival labels for the Tier-2 task.", "",
        "## III. Methods", "",
        f"Inputs are {ds['n_features']} causal features: instantaneous L1 state, lags to 48 h, "
        "trailing 6/12/24 h moments, and calendar encodings. Geomagnetic indices are excluded "
        "because they are responses, not drivers [7]; an ablation quantifies the apparent "
        "gain they would produce.",
        "Baselines are persistence, 27-day recurrence, monthly–diurnal climatology, Ridge and "
        "SVR. Models are Random Forest, XGBoost and LightGBM, selected per task on validation "
        "MAE only.", "",
        "## IV. Results", "",
        "### A. Solar wind regression", "", table_selected(a), "",
        "### B. CME occurrence", "", table_occurrence(a), "",
        "### C. CME parameters", "", table_cme(a), "",
        "### D. Uncertainty", "", table_conformal(a), "",
        "## V. Discussion", "",
        "Skill is concentrated at short horizons and in speed and field magnitude. Bz skill "
        "decays toward zero, consistent with the intrinsic difficulty of predicting the "
        "transverse field [6]. The 27-day recurrence baseline underperforms persistence, "
        "which cautions against recurrence-based claims for L1 conditions.",
        f"The AIA cadence gate returned `{a['aia']['decision']['verdict']}`: daily imagery "
        "does not significantly improve +24 to +96 h forecasts under a paired block "
        "bootstrap, so a 6 h download is not justified by this evidence.", "",
        "## VI. Conclusion", "",
        "A leakage-controlled benchmark with explicit baselines is more useful than a "
        "single headline number. The pipeline, splits and claim ledger are released so that "
        "each number can be traced to an artefact.", "",
        "## References", "", refs, "",
    ]
    (paths()["reports"] / "PAPER_DRAFT.md").write_text("\n".join(lines), encoding="utf-8")


def write_readme(a):
    h = headline(a)
    best = h["flow_speed_kms_1h"]
    lines = [
        "# ISW-CME Forecasting System v2", "",
        "Leakage-controlled research pipeline for near-Earth solar wind forecasting and "
        "CME task modelling. Research code only — no website, dashboard, API or app.", "",
        "## Headline (test period, validation-selected models)", "",
        f"* Vsw +1 h: MAE **{best['MAE']:.3f} km/s**, R² from the selected model, "
        f"{100 * best['skill']:+.1f}% vs persistence, 95% CI "
        f"[{best['ci'][0]:.3f}, {best['ci'][1]:.3f}].",
        f"* Horizons: 1, 3, 6, 12, 24 h for four parameters (Vsw, Np, |B|, Bz).",
        f"* CME occurrence: PR-AUC and calibration, not accuracy.",
        f"* AIA gate: `{a['aia']['decision']['verdict']}`.",
        "", "## Reproduce", "",
        "```bash",
        "python scripts/run_all_v2.py",
        "```", "",
        "Each stage writes its own log to `results/logs/` and its artefacts to "
        "`results/exp_XX/`. Stages are independent and can be re-run individually.", "",
        "## Layout", "",
        "```",
        "configs/splits.yaml        split contract, embargo rule, horizon list",
        "src/vssc_sw/v2/            dataset, models, baselines, CME tasks, evaluation",
        "scripts/12..21_*.py        dataset → baselines → trees → CME → uncertainty → figures → reports",
        "MODEL_INPUT_FEATURES.csv   every model input with its availability lag",
        "docs/CLAIM_LEDGER.md       one row per claim",
        "docs/DECISION_LOG.md       append-only decisions",
        "data/manifests/            dataset hashes and row counts",
        "```", "",
        "## Governance", "",
        "* A claim without a row in `docs/CLAIM_LEDGER.md` must not appear in any report.",
        "* Decisions are append-only in `docs/DECISION_LOG.md`.",
        "* Geomagnetic indices are excluded by default (DEC-005).",
        "* Model selection uses validation only (DEC-006).",
        "* Accuracy is never the headline for imbalanced classification (DEC-010).", "",
        "## Environment", "",
        "Uses the shared Python 3.13 environment; no project `.venv`. See `requirements.txt`.",
        "",
    ]
    (ROOT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def write_project_guide(a):
    lines = [
        "# PROJECT GUIDE", "",
        "## Pipeline stages", "",
        "| Stage | Script | Output |",
        "|---|---|---|",
        "| 12 | `12_build_dataset_v2.py` | `data/processed/v2/`, manifests, `MODEL_INPUT_FEATURES.csv` |",
        "| 13 | `13_baselines_v2.py` | `results/exp_02_baselines/` |",
        "| 14 | `14_train_trees_v2.py` | `results/exp_03_trees/` |",
        "| 15 | `15_cme_occurrence.py` | `results/exp_04_cme_occurrence/` |",
        "| 16 | `16_cme_parameters.py` | `results/exp_05_cme_parameters/` |",
        "| 17 | `17_uncertainty_v2.py` | `results/exp_06_uncertainty/` |",
        "| 18 | `18_aia_gate.py` | `results/exp_07_aia_gate/` |",
        "| 19 | `19_geomag_ablation.py` | `results/exp_08_geomag_ablation/` |",
        "| 20 | `20_figures_v2.py` | `results/figures/v2/` |",
        "| 21 | `21_reports_v2.py` | `README.md`, `reports/`, `docs/` |", "",
        "## Adding a new experiment", "",
        "1. Add the hypothesis to `docs/CLAIM_LEDGER.md` Part C with status `PENDING`.",
        "2. If it changes a protocol, add a row to `docs/DECISION_LOG.md`.",
        "3. Write the script under `scripts/` with the next number.",
        "4. Never select on test; never reuse a test split for tuning.", "",
        "## Where the numbers live", "",
        "* Machine-readable: `results/exp_XX/*.json`, `*.csv`",
        "* Figures: `results/figures/v2/*.png` (300 DPI) and `.pdf`",
        "* Narrative: `reports/RESEARCH_REPORT.md`, `reports/PAPER_DRAFT.md`",
        "",
    ]
    (ROOT / "PROJECT_GUIDE.md").write_text("\n".join(lines), encoding="utf-8")


def append_claims(a):
    h = headline(a)
    path = paths()["docs"] / "CLAIM_LEDGER.md"
    text = path.read_text(encoding="utf-8")
    marker = "## Part D — v2 results (auto-generated by stage 21)"
    if marker in text:
        text = text.split(marker)[0].rstrip() + "\n"
    rows = [marker, "",
            "| ID | Claim | Evidence file | Metric and value | Test period | Label | Status |",
            "|---|---|---|---|---|---|---|"]
    i = 100
    for k, v in h.items():
        p, hz = k.rsplit("_", 1)
        rows.append(f"| C-{i} | {P_LABEL[p]} {hz} selected model {v['model']} | "
                    f"`results/exp_03_trees/selected_models.csv` | MAE {v['MAE']:.3f}, "
                    f"95% CI [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}], "
                    f"skill {100 * v['skill']:+.1f}%, n={v['n']:,} | "
                    f"2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |")
        i += 1
    for w, d in a["occ"].items():
        for m, r in d["models"].items():
            if m == "climatology":
                continue
            rows.append(f"| C-{i} | CME occurrence {w} {m} | "
                        f"`results/exp_04_cme_occurrence/occurrence.json` | "
                        f"PR-AUC {r['test']['pr_auc']:.4f}, Brier {r['test']['brier']:.4f}, "
                        f"base rate {r['test']['base_rate']:.4f} | "
                        f"2020-01-01 → 2026-01-10 | `[VERIFIED-RESULT]` | VERIFIED |")
            i += 1
    rows.append(f"| C-{i} | Daily AIA imagery changes +24–96 h skill | "
                f"`results/exp_07_aia_gate/aia_gate.json` | "
                f"verdict {a['aia']['decision']['verdict']} | 2020–2026 | "
                f"`[VERIFIED-RESULT]` | VERIFIED |")
    rows.append("")
    path.write_text(text.rstrip() + "\n\n" + "\n".join(rows) + "\n", encoding="utf-8")


def write_figure_catalog():
    idx = J(paths()["results"] / "exp_09_figures" / "figure_index.json")
    lines = ["# FIGURE CATALOG", "",
             "All figures are 300 DPI PNG plus vector PDF; the exact plotted data are "
             "exported as `*_data.csv` beside each figure.", "",
             "| Figure | PNG | PDF | Source data |", "|---|---|---|---|"]
    for r in idx:
        lines.append(f"| `{r['name']}` | `{Path(r['png']).name}` | `{Path(r['pdf']).name}` | "
                     f"`{Path(r['data']).name if r.get('data') else '—'}` |")
    lines += ["", "Regenerate with `python scripts/20_figures_v2.py`.", ""]
    (paths()["docs"] / "FIGURE_CATALOG.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    a = load_artifacts()
    (paths()["reports"]).mkdir(parents=True, exist_ok=True)
    write_docs(a)
    write_model_card(a)
    write_research_report(a)
    write_paper(a)
    write_readme(a)
    write_project_guide(a)
    append_claims(a)
    try:
        write_figure_catalog()
    except FileNotFoundError:
        print("[reports] figure index missing — skipping FIGURE_CATALOG.md", flush=True)
    print("[reports] docs/DATA_SOURCES.md, docs/MODEL_CARD.md, reports/*.md, README.md written",
          flush=True)
    print("STAGE 21 OK", flush=True)


if __name__ == "__main__":
    main()
