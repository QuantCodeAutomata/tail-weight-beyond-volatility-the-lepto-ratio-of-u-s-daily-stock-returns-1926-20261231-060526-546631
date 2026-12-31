"""Alternative volatility filters: RiskMetrics EWMA (λ = 0.94) and rolling 21-day standardization.

Reproduces the EWMA and rolling rows of Table 3 and the ranking of the four filters of
Section 7, and checks the estimation-noise argument on Gaussian returns of constant
volatility.
"""

import numpy as np
import pandas as pd

from data.data_loader import load_market_excess_returns
from data.generate_synthetic import draw_samples
from src import config
from src.inference import filter_table
from src.paper_table3 import TABLE3_PAPER
from src.report import comparison_row, save_comparison, save_table, table_comparisons
from src.volatility import ewma_filter, fit_garch, rolling_filter

SERIES = ("EWMA", "Rolling 21-day")
# Section 7: filters ordered by the share of the excess they remove.
RANKING_PAPER = ("GJR-t", "GARCH-normal", "EWMA", "Rolling 21-day")


def parameter_free_filters(returns: pd.Series) -> dict[str, pd.Series]:
    """Returns standardized by the EWMA and rolling filters; nothing is estimated."""
    return {
        "EWMA": ewma_filter(returns).standardized,
        "Rolling 21-day": rolling_filter(returns).standardized,
    }


def noise_check(returns: pd.Series, n_samples: int = config.NULL_SAMPLES) -> pd.DataFrame:
    """Apply both filters to iid N(0,1) returns on the same dates.

    The true volatility is constant, so any excess over the Gaussian null after
    standardization is caused by the error of the volatility estimate alone.
    """
    rng = np.random.default_rng(config.SEED)
    noise = pd.Series(draw_samples("normal", (len(returns),), rng), index=returns.index, name="noise")
    table = filter_table(noise, parameter_free_filters(noise), n_samples)
    table["series"] = table["series"].replace({"raw": "unfiltered"})
    return table[["series", "mean_lr2", "null_mean", "excess", "pooled_z"]]


def mean_convention_sensitivity(returns: pd.Series, n_samples: int = config.NULL_SAMPLES) -> pd.DataFrame:
    """Table 3 statistics of both filters under other mean conventions (the paper specifies none)."""
    mean = float(returns.mean())
    previous = returns.rolling(config.ROLLING_WINDOW)
    window_demeaned = (returns - previous.mean().shift(1)) / previous.std(ddof=0).shift(1)
    variants = {
        "EWMA, zero mean": ewma_filter(returns).standardized,
        "EWMA, full-sample mean": ewma_filter(returns, mean=mean).standardized,
        "Rolling 21-day, zero mean": rolling_filter(returns).standardized,
        "Rolling 21-day, full-sample mean": rolling_filter(returns, mean=mean).standardized,
        "Rolling 21-day, window mean": window_demeaned.dropna(),
    }
    table = filter_table(returns, variants, n_samples)
    return table[table["series"] != "raw"]


def run(returns: pd.Series, n_samples: int = config.NULL_SAMPLES) -> dict[str, pd.DataFrame]:
    """Table 3 for all four filters and the noise check."""
    filtered = {
        "GARCH-normal": fit_garch(returns).standardized,
        "GJR-t": fit_garch(returns, asymmetric=True, student_t=True).standardized,
        **parameter_free_filters(returns),
    }
    return {
        "table3": filter_table(returns, filtered, n_samples),
        "noise_check": noise_check(returns, n_samples),
        "mean_convention": mean_convention_sensitivity(returns, n_samples),
    }


def comparison_rows(result: dict[str, pd.DataFrame]) -> list[dict[str, object]]:
    """The EWMA and rolling rows of Table 3 and the ranking of the filters."""
    table = result["table3"]
    paper = {name: TABLE3_PAPER[name] for name in SERIES}
    rows = table_comparisons(table, "series", paper, "Table 3")
    filters = table[table["series"] != "raw"]
    order = list(filters.sort_values("share_removed", ascending=False)["series"])
    for rank, name in enumerate(RANKING_PAPER, start=1):
        rows.append(comparison_row(f"share removed, rank of {name}", str(rank), order.index(name) + 1, "exact"))
    return rows


def main() -> None:
    """Run the experiment on the full sample and save its aggregates."""
    result = run(load_market_excess_returns())
    save_table(result["table3"], "exp5_table3")
    save_table(result["noise_check"], "exp5_noise_check")
    save_table(result["mean_convention"], "exp5_mean_convention")
    save_comparison(comparison_rows(result), "exp5")


if __name__ == "__main__":
    main()
