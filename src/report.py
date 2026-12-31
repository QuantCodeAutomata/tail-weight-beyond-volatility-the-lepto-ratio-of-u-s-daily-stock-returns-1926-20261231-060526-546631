"""Comparison of replicated numbers with the paper's and saving of tables and figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from src import config

REPRODUCED = "reproduced"
PARTIAL = "partially reproduced"
NOT_REPRODUCED = "not reproduced"
KINDS = ("value", "exact", "at_most")


def rounding_half_unit(printed: str) -> float:
    """Half a unit of the last digit of a number as printed, e.g. 0.005 for ``"0.17"``."""
    mantissa = printed.lower().split("e")
    decimals = len(mantissa[0].partition(".")[2])
    exponent = int(mantissa[1]) if len(mantissa) > 1 else 0
    return 0.5 * 10.0 ** (exponent - decimals)


def verdict(printed: str, value: float, kind: str = "value") -> str:
    """Verdict of a replicated ``value`` against the paper's printed number.

    ``value`` entries are reproduced within the paper's rounding or within 10% with the
    same sign, and not reproduced with the opposite sign or beyond 50%. ``exact``
    entries (years, counts fixed by the data) must match within rounding. ``at_most``
    entries are bounds stated by the paper.
    """
    if kind not in KINDS:
        raise ValueError(f"Unknown kind: {kind}")
    paper = float(printed)
    half_unit = rounding_half_unit(printed)
    difference = abs(value - paper)
    if difference <= half_unit * (1 + 1e-9) or (kind == "at_most" and value <= paper):
        return REPRODUCED
    if kind == "exact" or paper == 0 or value * paper < 0:
        return NOT_REPRODUCED
    relative = difference / abs(paper)
    if relative <= 0.10:
        return REPRODUCED
    return NOT_REPRODUCED if relative > 0.50 else PARTIAL


def comparison_row(quantity: str, printed: str, value: float, kind: str = "value") -> dict[str, object]:
    """One row of a paper-versus-replication table."""
    return {
        "quantity": quantity,
        "paper": printed,
        "replicated": float(f"{value:.6g}"),
        "verdict": verdict(printed, float(value), kind),
    }


def table_comparisons(
    table: pd.DataFrame, key: str, paper: dict[str, dict[str, tuple[str, str]]], label: str
) -> list[dict[str, object]]:
    """Comparison rows of a result table against ``paper``: row name -> column -> (value, kind)."""
    indexed = table.set_index(key)
    return [
        comparison_row(f"{label} {name}: {column}", printed, indexed.loc[name, column], kind)
        for name, columns in paper.items()
        for column, (printed, kind) in columns.items()
    ]


def save_table(table: pd.DataFrame, name: str, results_dir: str = config.RESULTS_DIR) -> Path:
    """Write an aggregate table (never a date-indexed series) as CSV into ``results/``."""
    if isinstance(table.index, pd.DatetimeIndex) or table.index.name == "fiscal_year":
        raise ValueError("per-date or per-year series are not written to results/")
    path = Path(results_dir) / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, float_format="%.6g")
    return path


def save_comparison(rows: list[dict[str, object]], name: str, results_dir: str = config.RESULTS_DIR) -> pd.DataFrame:
    """Save and print the comparison table of one experiment."""
    table = pd.DataFrame(rows)
    save_table(table, f"{name}_comparison", results_dir)
    print(table.to_string(index=False))
    print(table["verdict"].value_counts().to_string())
    return table


def save_figure(figure: Figure, name: str, results_dir: str = config.RESULTS_DIR) -> Path:
    """Write a static PNG figure into ``results/`` and close it."""
    path = Path(results_dir) / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path
