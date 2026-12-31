"""Pooled versus annual lepto ratios and the law of total cumulance decomposition of pooled excess kurtosis.

Reproduces the pooled ratios, z-statistics, cumulance and kurtosis decompositions and
the pooled Geary bound of Section 8.
"""

import numpy as np
import pandas as pd

from data.data_loader import load_market_excess_returns
from src import config
from src.inference import filter_table
from src.lepto import lepto_regression
from src.pooled import cumulance_decomposition, pooled_geary_bound
from src.report import comparison_row, save_comparison, save_table, table_comparisons
from src.simulation import null_distributions
from src.volatility import fit_garch

GAUSSIAN_LEPTO = 1.0 - 2.0 / np.pi
# Section 8: series -> column -> (printed value, comparison kind).
POOLED_PAPER = {
    "raw": {"lr2": ("0.578", "value"), "z": ("104", "value")},
    "GARCH-normal": {"lr2": ("0.444", "value"), "share_removed": ("0.61", "value")},
    "GJR-t": {"lr2": ("0.441", "value"), "z": ("38", "value")},
}
# Section 8: quantities of the cumulance and kurtosis decompositions.
CUMULANCE_PAPER = {
    "pooled_kappa4": ("21.75", "value"),
    "within_kappa4": ("15.38", "value"),
    "between_kappa4": ("6.17", "value"),
    "mean_terms_share": ("0.01", "at_most"),
    "c2": ("1.5", "value"),
    "kappa_tilde": ("4.5", "value"),
    "pooled_excess_kurtosis": ("16.1", "value"),
    "direct_term": ("4.6", "value"),
    "amplification_term": ("6.9", "value"),
    "annual_mean_excess_kurtosis": ("3.6", "value"),
    "cross_year_share": ("0.78", "value"),
}
BOUND_PAPER = {
    "pooled_lr2": ("0.578", "value"),
    "within_year_bound": ("0.587", "value"),
    "annual_average_bound": ("0.466", "value"),
}


def pooled_ratios(returns: pd.Series, series: dict[str, pd.Series], n_samples: int) -> pd.DataFrame:
    """One lepto-regression per full series against the Gaussian null of the same length.

    ``share_removed`` is measured from the Gaussian population level 1 - 2/pi.
    """
    nulls = null_distributions([len(values) for values in series.values()], n_samples)
    rows = []
    for name, values in series.items():
        ratio = lepto_regression(values.to_numpy())["lr2"]
        null = nulls[len(values)]
        rows.append(
            {
                "series": name,
                "n_days": len(values),
                "lr2": ratio,
                "null_mean": float(null.mean()),
                "null_sd": float(null.std(ddof=1)),
                "z": float((ratio - null.mean()) / null.std(ddof=1)),
            }
        )
    table = pd.DataFrame(rows)
    raw_excess = lepto_regression(returns.to_numpy())["lr2"] - GAUSSIAN_LEPTO
    table["share_removed"] = 1.0 - (table["lr2"] - GAUSSIAN_LEPTO) / raw_excess
    return table


def run(returns: pd.Series, n_samples: int = config.POOLED_NULL_SAMPLES) -> dict[str, pd.DataFrame]:
    """Pooled ratios, within-year shares removed and the two decompositions."""
    filtered = {
        "GARCH-normal": fit_garch(returns).standardized,
        "GJR-t": fit_garch(returns, asymmetric=True, student_t=True).standardized,
    }
    cumulance = cumulance_decomposition(returns)
    cumulance["cross_year_share"] = (
        1.0 - cumulance["annual_mean_excess_kurtosis"] / cumulance["pooled_excess_kurtosis"]
    )
    return {
        "pooled": pooled_ratios(returns, {"raw": returns, **filtered}, n_samples),
        "within_year": filter_table(returns, filtered)[["series", "mean_lr2", "excess", "share_removed"]],
        "cumulance": pd.DataFrame([cumulance]),
        "geary_bound": pd.DataFrame([pooled_geary_bound(returns)]),
    }


def comparison_rows(result: dict[str, pd.DataFrame]) -> list[dict[str, object]]:
    """Every Section 8 number next to its replication."""
    rows = table_comparisons(result["pooled"], "series", POOLED_PAPER, "pooled")
    for key, targets in (("cumulance", CUMULANCE_PAPER), ("geary_bound", BOUND_PAPER)):
        values = result[key].iloc[0]
        rows += [comparison_row(f"{key}: {name}", value, values[name], kind) for name, (value, kind) in targets.items()]
    return rows


def main() -> None:
    """Run the experiment on the full sample and save its aggregates."""
    result = run(load_market_excess_returns())
    for name, table in result.items():
        save_table(table, f"exp7_{name}")
    save_comparison(comparison_rows(result), "exp7")


if __name__ == "__main__":
    main()
