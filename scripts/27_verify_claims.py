"""Stage 27 — verify that `docs/CLAIM_LEDGER.md` Part D still matches the artefacts.

Part D is rendered from `results/` by stage 21. If a model or prediction is re-run and the
ledger is not regenerated, the ledger silently keeps quoting the old numbers, which is the
one failure mode the ledger exists to prevent. This stage rebuilds the section from the
artefacts on disk and diffs it against the committed file, row by row.

Exit code is non-zero when any row differs, so `run_all_v2.py` fails loudly instead of
finishing with a stale claim table.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402


def _load_reports_module():
    p = ROOT / "scripts" / "21_reports_v2.py"
    spec = importlib.util.spec_from_file_location("reports_v2", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _claim_id(line: str) -> str:
    if line.startswith("| C-"):
        return line.split("|")[1].strip()
    return "—"


def n_cells(line: str) -> int:
    """Cells in a markdown row, where `\\|` is content and a bare `|` ends a cell.

    A bare pipe inside a claim text (`|delta MAE|`) splits the row into extra
    columns that render as a broken table, yet a text diff cannot see it because
    the same bug regenerates the same broken row. Counting cells catches it.
    """
    cells, i = 0, 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line) and line[i + 1] == "|":
            i += 2
            continue
        if line[i] == "|":
            cells += 1
        i += 1
    return cells


def _header_pipes(rows: list[str]) -> int | None:
    """Pipe count of the Part D table header, the reference shape for every row."""
    for ln in rows:
        if ln.startswith("| ID |"):
            return n_cells(ln)
    return None


def compare_rows(expected: list[str], actual: list[str],
                 header_pipes: int | None = None) -> dict:
    """Row-level diff of two rendered Part D sections (tables already trimmed).

    `header_pipes` is the pipe count of the table header row; it is the reference
    shape. Without one, the narrowest row is used, because an escaping mistake can
    only add pipes, never remove them.
    """
    exp_claims = {_claim_id(ln): ln for ln in expected if ln.startswith("| C-")}
    act_claims = {_claim_id(ln): ln for ln in actual if ln.startswith("| C-")}

    drifted, missing, extra = [], [], []
    for cid, line in exp_claims.items():
        if cid not in act_claims:
            missing.append(cid)
        elif act_claims[cid] != line:
            drifted.append(cid)
    for cid in act_claims:
        if cid not in exp_claims:
            extra.append(cid)

    # every claim row must have the same number of columns as the rest of the table.
    # An escaping mistake can only *add* pipes, so the narrowest row is the shape the
    # table is meant to have; wider rows are the malformed ones.
    widths: dict[str, set[int]] = {}
    for cid, ln in exp_claims.items():
        widths.setdefault(cid, set()).add(n_cells(ln))
    for cid, ln in act_claims.items():
        widths.setdefault(cid, set()).add(n_cells(ln))
    narrow = (header_pipes if header_pipes is not None
              else (min(min(w) for w in widths.values()) if widths else 0))
    bad_shape = sorted({cid for cid, w in widths.items() if w != {narrow}},
                       key=lambda c: (int(c.split("-")[1])
                                      if c.split("-")[1].isdigit() else 0))

    ids = list(exp_claims)
    contiguous = all(int(b.split("-")[1]) == int(a.split("-")[1]) + 1
                     for a, b in zip(ids, ids[1:], strict=False)) if ids else True
    return {
        "n_claim_rows": len(exp_claims),
        "n_matched": len(exp_claims) - len(drifted) - len(missing),
        "n_drifted": len(drifted),
        "n_missing_from_file": len(missing),
        "n_extra_in_file": len(extra),
        "drifted_ids": drifted,
        "missing_ids": missing,
        "extra_ids": extra,
        "n_cells_expected": narrow,
        "n_bad_shape": len(bad_shape),
        "bad_shape_ids": bad_shape,
        "prose_header_matches": bool(expected[:4] == actual[:4]),
        "ids_contiguous": bool(contiguous),
        "first_id": ids[0] if ids else None,
        "last_id": ids[-1] if ids else None,
        "expected": exp_claims,
        "actual": act_claims,
    }


def main():
    P = paths()
    out = P["results"] / "exp_14_claim_verification"
    out.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print("STAGE 27 — claim-ledger verification", flush=True)
    print("=" * 70, flush=True)

    mod = _load_reports_module()
    a = mod.load_artifacts()
    expected = [ln.rstrip() for ln in mod.build_claim_rows(a)]

    ledger = P["docs"] / "CLAIM_LEDGER.md"
    text = ledger.read_text(encoding="utf-8")
    if mod.CLAIM_MARKER not in text:
        print(f"[verify] FAILED: Part D marker missing from {ledger.name}", flush=True)
        return 1
    rest = text.split(mod.CLAIM_MARKER, 1)[1]
    if rest.startswith("\r\n"):
        rest = rest[2:]
    elif rest.startswith("\n"):
        rest = rest[1:]
    actual = [mod.CLAIM_MARKER] + [ln.rstrip() for ln in rest.splitlines()]
    # drop trailing blank lines on both sides so formatting-only tails do not count
    while actual and not actual[-1].strip():
        actual.pop()
    while expected and not expected[-1].strip():
        expected.pop()

    exp_claims = {_claim_id(ln): ln for ln in expected if ln.startswith("| C-")}
    act_claims = {_claim_id(ln): ln for ln in actual if ln.startswith("| C-")}

    cmp = compare_rows(expected, actual, header_pipes=_header_pipes(expected))
    drifted, missing, extra = (cmp["drifted_ids"], cmp["missing_ids"], cmp["extra_ids"])
    prose_ok = cmp["prose_header_matches"]
    bad_shape = cmp["bad_shape_ids"]

    summary = {k: v for k, v in cmp.items() if k not in ("expected", "actual")}
    summary["verdict"] = ("PASS" if not (drifted or missing or extra or bad_shape
                                        or not prose_ok) else "FAIL")
    with open(out / "claim_verification.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[verify] rows {summary['n_claim_rows']} ({summary['first_id']}.."
          f"{summary['last_id']}), matched {summary['n_matched']}, "
          f"drifted {len(drifted)}, missing {len(missing)}, extra {len(extra)}, "
          f"malformed {len(bad_shape)}", flush=True)
    for cid in drifted[:5]:
        print(f"[verify] DRIFT {cid}", flush=True)
        print(f"[verify]   file: {act_claims[cid][:160]}", flush=True)
        print(f"[verify]   now : {exp_claims[cid][:160]}", flush=True)
    for cid in bad_shape[:10]:
        got = sorted({n_cells(ln) for ln in (exp_claims.get(cid), act_claims.get(cid))
                      if ln})
        print(f"[verify] MALFORMED {cid}: {got} unescaped pipe(s) in the "
              f"regenerated/file row, expected {cmp['n_cells_expected']} "
              f"(write a literal pipe as \\|)", flush=True)
    if not prose_ok:
        print("[verify] DRIFT in the Part D header prose", flush=True)
    if not cmp["ids_contiguous"]:
        print("[verify] WARNING: claim ids are not contiguous", flush=True)

    if summary["verdict"] == "PASS":
        print("STAGE 27 OK", flush=True)
        return 0
    print("[verify] FAILED: regenerate the ledger with scripts/21_reports_v2.py", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
