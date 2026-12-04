"""Artefact integrity: committed results must be strict JSON, and skill scores
must not become NaN just because a reference series has gaps.

Both checks exist because of COR-11: `skill_score` used to average over gaps,
so the persistence model's own missing values turned *every* baseline skill
value into NaN, and `json.dump` wrote those NaNs into a committed artefact
where they sat unnoticed until the stage was re-run at a later revision.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _reject(token: str) -> float:
    raise ValueError(f"non-standard JSON constant {token!r}")


def test_skill_score_ignores_rows_where_the_reference_is_missing():
    from vssc_sw.v2.eval import skill_score

    y = np.array([1.0, 2.0, 3.0, np.nan])
    p = np.array([2.0, 2.0, 3.0, 3.0])
    ref = np.array([0.0, np.nan, np.nan, 3.0])
    # rows 0 and 3 are complete on all three series: |1-0| and |3-3| on both sides
    assert skill_score(y, p, ref) == pytest.approx(0.0)


def test_persistence_is_exactly_zero_skill_against_itself():
    from vssc_sw.v2.eval import skill_score

    y = np.array([1.0, 2.0, np.nan, 4.0])
    pers = np.array([1.5, 1.5, np.nan, 4.5])
    assert skill_score(y, pers, pers) == 0.0


def test_skill_score_is_nan_only_when_nothing_can_be_compared():
    from vssc_sw.v2.eval import skill_score

    assert math.isnan(skill_score([np.nan], [np.nan], [np.nan]))


def test_committed_artefacts_are_strict_json():
    """NaN and Infinity are Python extensions, not JSON: a strict parser must cope."""
    files = sorted((ROOT / "results").rglob("*.json"))
    files += sorted((ROOT / "data" / "manifests").glob("*.json"))
    assert len(files) > 100, f"expected the committed artefact tree, found {len(files)} files"
    bad = []
    for f in files:
        try:
            json.loads(f.read_text(encoding="utf-8"), parse_constant=_reject)
        except ValueError as exc:
            bad.append(f"{f.relative_to(ROOT)}: {exc}")
    assert not bad, "artefacts contain non-standard JSON constants:\n" + "\n".join(bad[:10])


def test_baseline_skill_is_finite_and_persistence_scores_zero():
    path = ROOT / "results" / "exp_02_baselines" / "baselines.json"
    if not path.exists():
        pytest.skip(f"missing artefact {path.relative_to(ROOT)}")
    data = json.loads(path.read_text(encoding="utf-8"))
    skills = [split["skill_vs_persistence"]
              for entry in data.values() for split in entry.values()]
    assert skills and all(math.isfinite(v) for v in skills)
    for key, entry in data.items():
        if key.startswith("persistence_"):
            assert entry["test"]["skill_vs_persistence"] == pytest.approx(0.0)


def test_repro_ignores_only_run_time_metadata():
    from vssc_sw.v2 import repro

    diffs = repro.compare_json({"train_seconds": 0.61, "metrics": {"MAE": 1.0}},
                               {"train_seconds": 0.47, "metrics": {"MAE": 1.0}})
    assert [d.path for d in diffs] == ["train_seconds"]
    assert diffs[0].ignored
    assert repro.summarise(diffs)["reproduces"]


def test_repro_counts_a_nan_that_became_a_number_as_a_difference():
    from vssc_sw.v2 import repro

    diffs = repro.compare_json({"skill": float("nan")}, {"skill": 0.0})
    assert [(d.kind, d.path) for d in diffs] == [("changed", "skill")]
    assert not repro.summarise(diffs)["reproduces"]
    # NaN on both sides means "not defined" in both trees: the same statement
    assert repro.compare_json({"skill": float("nan")}, {"skill": float("nan")}) == []


def test_repro_reports_added_keys_and_row_counts():
    from vssc_sw.v2 import repro

    assert [(d.kind, d.path) for d in repro.compare_json({"a": 1}, {"a": 1, "b": 2})] == [
        ("added", "b")]
    assert [(d.kind, d.path) for d in repro.compare_json({"a": 1}, {})] == [("removed", "a")]
    assert repro.compare_json({"x": [1, 2]}, {"x": [1, 2, 3]})[0].kind == "rows"


def test_repro_csv_compares_parsed_numbers_and_cells():
    from vssc_sw.v2 import repro

    old = "model,MAE,train_seconds\nridge,1.000000000000001,0.6\n"
    new = "model,MAE,train_seconds\nridge,1.000000000000002,0.4\n"
    tolerant = repro.compare_csv(old, new, tol=1e-9)
    assert [d.path for d in tolerant] == ["train_seconds[row 2]"], \
        "1e-15 drift is inside a 1e-9 tolerance; only the timing cell remains"
    assert repro.summarise(tolerant)["reproduces"], "timing alone must not fail the check"
    exact = repro.compare_csv(old, new)
    assert {d.path for d in exact} == {"MAE[row 2]", "train_seconds[row 2]"}
    assert not repro.summarise(exact)["reproduces"]
    real = repro.compare_csv("m,MAE\nridge,1.0\n", "m,MAE\nridge,1.5\n")
    assert [(d.kind, d.path) for d in real] == [("changed", "MAE[row 2]")]

def test_generated_decision_range_matches_the_log():
    """README's "DEC-001 ... DEC-NNN" line is written by stage 21, so it must equal
    the log's real range: adding a decision without regenerating the report leaves
    a stale number in a generated file (DEC-044, the defect class of COR-11)."""
    log = (ROOT / "docs" / "DECISION_LOG.md").read_text(encoding="utf-8")
    ids = sorted({int(m) for m in re.findall(r"\bDEC-(\d{3})\b", log)})
    assert ids and ids == list(range(ids[0], ids[-1] + 1)), f"DEC ids are not contiguous: {ids}"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"DEC-(\d{3})\s*(?:\u2026|\.\.\.|to)\s*DEC-(\d{3})", readme)
    assert m, "README no longer states the decision range"
    assert (int(m.group(1)), int(m.group(2))) == (ids[0], ids[-1]), (
        f"README says DEC-{m.group(1)}..DEC-{m.group(2)}, log ends at DEC-{ids[-1]:03d}: "
        "re-run python scripts/21_reports_v2.py")

def _cells(line: str) -> list[str]:
    """Split a markdown row on unescaped pipes; `\\|` is content."""
    out, cur, i = [], [], 0
    while i < len(line):
        if line[i] == chr(92) and i + 1 < len(line) and line[i + 1] == "|":
            cur.append("\\|")
            i += 2
            continue
        if line[i] == "|":
            out.append("".join(cur))
            cur = []
            i += 1
            continue
        cur.append(line[i])
        i += 1
    out.append("".join(cur))
    return out


def test_decision_log_rows_match_the_table_header():
    """Every DEC row must have the header's column count.

    A body pasted whole into one cell (or a `|delta MAE|` left unescaped) renders
    the table with shifted columns, and the status word lands in the Evidence
    column where a reader will take it for a citation. Cheap to check, invisible
    to a text diff.
    """
    lines = (ROOT / "docs" / "DECISION_LOG.md").read_text(encoding="utf-8").splitlines()
    header = next(ln for ln in lines if ln.startswith("| ID | Date | Decision"))
    want = len(_cells(header)) - 2  # drop the empty cells outside the outer pipes
    rows = [ln for ln in lines if ln.startswith("| DEC-")]
    assert rows, "no decision rows found"
    wrong = {_cells(ln)[1].strip(): len(_cells(ln)) - 2
             for ln in rows if len(_cells(ln)) - 2 != want}
    assert not wrong, (
        f"header has {want} columns, these rows do not: {wrong} "
        "(escape a literal pipe as \\|, and keep one cell per column)")


def test_completion_report_attests_the_current_decision_count():
    """Stage 30 records how many decisions the log holds (A-001). Adding a decision
    without re-running stage 30 leaves a stale count in a machine-verified report,
    so the gate says which command to run instead of shipping it (DEC-044)."""
    path = ROOT / "results" / "exp_17_completion" / "completion.json"
    if not path.exists():
        pytest.skip(f"missing artefact {path.relative_to(ROOT)}")
    rep = json.loads(path.read_text(encoding="utf-8"))
    attested = [a for a in rep["attestations"] if a["id"] == "A-001"][0]["value"]
    log = (ROOT / "docs" / "DECISION_LOG.md").read_text(encoding="utf-8")
    ids = sorted({int(m) for m in re.findall(r"\bDEC-(\d{3})\b", log)})
    assert attested["n_decisions"] == len(ids), (
        f"completion.json attests {attested['n_decisions']} decisions, the log holds "
        f"{len(ids)}: re-run python scripts/30_completion_report_v2.py")
    assert attested["last"] == f"DEC-{ids[-1]:03d}"
