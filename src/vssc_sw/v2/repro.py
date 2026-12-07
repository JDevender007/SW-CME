"""Reproducibility comparison for the numeric artefacts (DEC-044).

A research repository claims that re-running a stage reproduces its committed
results. That claim is only worth something if it can be checked, so the check
is defined here once and used by `scripts/compare_results.py`:

* two artefacts are compared after **parsing**, never as bytes, so line endings,
  key order and float formatting cannot mask or fake a difference;
* numeric cells must match within an explicit tolerance (bit-identical by
  default - the pipeline is seeded, so there is no reason to tolerate drift);
* a cell that is unavailable on both sides (``NaN``) counts as equal: it means
  "not defined here" in both trees, which is the same statement;
* run-time metadata is **reported but not counted** as a difference. Wall-clock
  seconds cannot reproduce by construction, so counting them would make every
  comparison fail and the check would be ignored. Ignored fields are named in
  :data:`IGNORED_KEYS` and their number is printed, never hidden.

The distinction matters: "reproduces" means every *scientific* number is the
same, and says nothing about how long the machine took to compute it.
"""
from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from typing import Any, Final

#: Keys whose value is machine speed or wall-clock time, not a result.
IGNORED_KEYS: Final = frozenset({
    "train_seconds",
    "total_train_seconds",
    "fit_seconds",
    "predict_seconds",
    "elapsed_s",
    "seconds",
    "runtime_s",
    "wall_seconds",
    "generated_utc",
    "run_utc",
    "timestamp_utc_run",
    "started_utc",
    "finished_utc",
})


@dataclass(frozen=True)
class Diff:
    """One cell that differs between the committed and the current artefact."""

    kind: str
    """``changed``, ``added``, ``removed``, ``rows``, ``columns`` or ``type``."""

    path: str
    """Dotted JSON path, or ``column[row]`` for a CSV cell."""

    old: Any
    new: Any
    ignored: bool = False
    """True when the differing key is run-time metadata (see :data:`IGNORED_KEYS`)."""


def is_ignored(path: str) -> bool:
    """True when the last segment of a dotted path is run-time metadata."""
    return path.rsplit(".", 1)[-1] in IGNORED_KEYS


def _both_nan(a: Any, b: Any) -> bool:
    return (isinstance(a, float) and isinstance(b, float)
            and math.isnan(a) and math.isnan(b))


def _numbers_close(a: float, b: float, tol: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return _both_nan(a, b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _walk(a: Any, b: Any, path: str, out: list[Diff], tol: float) -> None:
    """Collect every difference between two parsed JSON values."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in a:
            child = f"{path}.{key}" if path else key
            if key not in b:
                out.append(Diff("removed", child, a[key], None, is_ignored(child)))
            else:
                _walk(a[key], b[key], child, out, tol)
        for key in b:
            if key not in a:
                child = f"{path}.{key}" if path else key
                out.append(Diff("added", child, None, b[key], is_ignored(child)))
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(Diff("rows", path or "<root>", len(a), len(b), is_ignored(path)))
            return
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _walk(x, y, f"{path}[{i}]", out, tol)
        return
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            out.append(Diff("changed", path, a, b, is_ignored(path)))
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not _numbers_close(float(a), float(b), tol):
            out.append(Diff("changed", path, a, b, is_ignored(path)))
        return
    if a != b:
        out.append(Diff("type" if type(a) is not type(b) else "changed",
                        path, a, b, is_ignored(path)))


def compare_json(old: Any, new: Any, tol: float = 0.0) -> list[Diff]:
    """Compare two parsed JSON documents (dicts, lists, scalars)."""
    out: list[Diff] = []
    _walk(old, new, "", out, tol)
    return out


def _cell(text: str) -> tuple[str, float | None]:
    """Classify a CSV cell as text or number without losing the original text."""
    stripped = text.strip()
    if stripped == "":
        return "empty", None
    try:
        return "number", float(stripped)
    except ValueError:
        return "text", None


def compare_csv(old: str, new: str, tol: float = 0.0) -> list[Diff]:
    """Compare two CSV documents cell by cell, numerically where possible."""
    rows_old = list(csv.reader(io.StringIO(old)))
    rows_new = list(csv.reader(io.StringIO(new)))
    out: list[Diff] = []
    head_old = rows_old[0] if rows_old else []
    head_new = rows_new[0] if rows_new else []
    if head_old != head_new:
        out.append(Diff("columns", "<header>", head_old, head_new))
        return out
    if len(rows_old) != len(rows_new):
        out.append(Diff("rows", "<rows>", len(rows_old) - 1, len(rows_new) - 1))
        return out
    for r, (ro, rn) in enumerate(zip(rows_old[1:], rows_new[1:], strict=True), start=2):
        for c, (co, cn) in enumerate(zip(ro, rn, strict=True)):
            name = head_old[c] if c < len(head_old) else f"col{c}"
            if co == cn:
                continue
            ko, vo = _cell(co)
            kn, vn = _cell(cn)
            differs = True
            if ko == "number" and kn == "number" and vo is not None and vn is not None:
                differs = not _numbers_close(vo, vn, tol)
            if differs:
                out.append(Diff("changed", f"{name}[row {r}]", co, cn, name in IGNORED_KEYS))
    return out


def summarise(diffs: list[Diff]) -> dict[str, Any]:
    """Count the differences that matter and the ones that were excused."""
    counted = [d for d in diffs if not d.ignored]
    by_kind: dict[str, int] = {}
    by_field: dict[str, int] = {}
    for d in counted:
        by_kind[d.kind] = by_kind.get(d.kind, 0) + 1
        name = d.path.rsplit(".", 1)[-1].split("[", 1)[0]
        by_field[name] = by_field.get(name, 0) + 1
    return {
        "n_counted": len(counted),
        "n_ignored": len(diffs) - len(counted),
        "by_kind": dict(sorted(by_kind.items())),
        "by_field": dict(sorted(by_field.items(), key=lambda kv: -kv[1])),
        "reproduces": not counted,
    }
