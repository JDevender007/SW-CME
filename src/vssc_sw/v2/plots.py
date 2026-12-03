"""Figure helpers: 300 DPI PNG + PDF, with the plotted data exported as CSV next to it."""
from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

DPI = 300
STYLE: dict[str, Any] = {
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 10,
    "legend.fontsize": 7.5, "legend.frameon": False,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
}
# matplotlib's stubs type rcParams keys as a Literal union, so no
# dict[str, ...] annotation can satisfy update(); the keys are the valid
# rcParams names and are validated at runtime by matplotlib itself. A cast
# rather than a "type: ignore" keeps this valid across stub versions: older
# matplotlib releases report the same ignore as unused, which is an error
# under warn_unused_ignores.
plt.rcParams.update(cast("Any", STYLE))

PALETTE = ["#1f4e79", "#c0504d", "#4f81bd", "#9bbb59", "#8064a2", "#f79646", "#2e75b6"]


def _project_root() -> Path:
    """Walk up from this file until the directory that holds `config/paths.yaml`."""
    here = Path(__file__).resolve()
    for cand in here.parents:
        if (cand / "config" / "paths.yaml").exists():
            return cand
    return here.parents[3]


def _rel(p: Path) -> str:
    """Path relative to the project root, so no artefact stores a drive letter."""
    root = _project_root()
    try:
        return p.resolve().relative_to(root).as_posix()
    except ValueError:
        return p.as_posix()


def save(fig, out_dir: Path, name: str, data: pd.DataFrame | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{name}.png"
    pdf = out_dir / f"{name}.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    rec = {"name": name, "png": _rel(png), "pdf": _rel(pdf)}
    if data is not None:
        csv = out_dir / f"{name}_data.csv"
        data.to_csv(csv, index=False)
        rec["data"] = _rel(csv)
    return rec


def annotate_n(ax, text: str) -> None:
    ax.text(0.02, 0.98, text, transform=ax.transAxes, va="top", ha="left", fontsize=7,
            color="#444444", bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc", "lw": 0.5})
