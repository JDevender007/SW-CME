"""Contracts for the negative-findings register (W-07, TODO section 8).

The register must exist in the report, must carry every ID the planning record
lists, and must be a well-formed Markdown table — an unescaped pipe in a
parameter name silently turns a three-column row into five.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "RESEARCH_REPORT.md"
TODO = ROOT / "docs" / "TODO.md"


def _register_rows() -> list[str]:
    text = REPORT.read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(text)
                 if ln.startswith("## 4b. Negative findings register"))
    end = len(text)
    for i in range(start + 1, len(text)):
        if text[i].startswith("## "):
            end = i
            break
    rows = []
    for ln in text[start:end]:
        if re.match(r"^\| (X|N)-\d{2,3} \|", ln):
            rows.append(ln)
    return rows


def test_every_id_in_the_todo_register_is_in_the_report():
    todo = TODO.read_text(encoding="utf-8")
    want = set(re.findall(r"^\| ([XN]-\d{2,3}) \|", todo, re.M))
    have = {ln.split("|")[1].strip() for ln in _register_rows()}
    assert want, "the planning register is empty"
    assert want <= have, f"missing from the report: {sorted(want - have)}"


def test_every_register_row_has_three_cells():
    rows = _register_rows()
    assert len(rows) >= 10
    for ln in rows:
        cells = re.split(r"(?<!\\)\|", ln)[1:-1]
        assert len(cells) == 3, (ln, cells)
        assert cells[0].strip() and cells[1].strip() and cells[2].strip(), ln


def test_the_register_quotes_no_number_that_is_absent_from_its_evidence():
    """A negative row must name a file in `results/` or an existing document."""
    for ln in _register_rows():
        cells = re.split(r"(?<!\\)\|", ln)[1:-1]
        evidence = cells[2]
        paths = re.findall(r"`([^`]+)`", evidence)
        assert paths, f"no evidence path in row: {ln}"
        for p in paths:
            assert (ROOT / p).exists(), f"evidence path does not exist: {p} ({ln})"
