"""Fiscal-year partition and annual statistics (Section 5)."""

import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.lepto import lepto_regression


def fiscal_year(dates: pd.DatetimeIndex) -> pd.Index:
    """Starting calendar year of the July-June fiscal year of each date."""
    return pd.Index(
        dates.year - (dates.month < config.FISCAL_YEAR_START_MONTH).astype(int), name="fiscal_year"
    )


def split_by_fiscal_year(series: pd.Series) -> dict[int, np.ndarray]:
    """Values of a date-indexed series grouped by fiscal year, missing values dropped."""
    clean = series.dropna()
    return {int(year): group.to_numpy() for year, group in clean.groupby(fiscal_year(clean.index))}


def year_statistics(values: np.ndarray) -> dict[str, float]:
    """Lepto-regression (1/n variance) and shape moments of one year of returns."""
    result = lepto_regression(values)
    kurtosis_excess = float(stats.kurtosis(values, fisher=True, bias=config.MOMENT_BIAS))
    result.update(
        n_days=int(len(values)),
        skew=float(stats.skew(values, bias=config.MOMENT_BIAS)),
        excess_kurtosis=kurtosis_excess,
        kurtosis=kurtosis_excess + 3.0,
        geary_bound=1.0 - result["geary"] ** 2,
    )
    return result


def annual_statistics(series: pd.Series) -> pd.DataFrame:
    """One row per fiscal year with the keys of :func:`year_statistics`."""
    table = pd.DataFrame.from_dict(
        {year: year_statistics(values) for year, values in split_by_fiscal_year(series).items()},
        orient="index",
    )
    table.index.name = "fiscal_year"
    return table


def annual_lepto_ratios(series: pd.Series) -> pd.Series:
    """Lepto ratio of each fiscal year of a (possibly standardized) return series."""
    return pd.Series(
        {year: lepto_regression(values)["lr2"] for year, values in split_by_fiscal_year(series).items()},
        name="lr2",
    ).rename_axis("fiscal_year")


def summary_table(annual: pd.DataFrame) -> pd.DataFrame:
    """Table 1: mean, median, min and max (with their years) of the annual statistics."""
    labels = {
        "lr2": "Lepto ratio",
        "sigma2": "Total energy (%^2)",
        "excess_kurtosis": "Excess kurtosis",
        "mad": "Mean absolute deviation (% per day)",
        "p_star": "Optimal left child p*",
    }
    rows = [
        {
            "statistic": label,
            "mean": annual[column].mean(),
            "median": annual[column].median(),
            "min": annual[column].min(),
            "min_year": int(annual[column].idxmin()),
            "max": annual[column].max(),
            "max_year": int(annual[column].idxmax()),
        }
        for column, label in labels.items()
    ]
    return pd.DataFrame(rows)
