"""Pooled lepto ratios and the law of total cumulance across fiscal years (Section 8)."""

import numpy as np
import pandas as pd

from src.annual import split_by_fiscal_year
from src.lepto import lepto_regression


def year_moments(returns: pd.Series) -> pd.DataFrame:
    """Day count, mean, central moments (1/n) and MAD of every fiscal year."""
    rows = {}
    for year, values in split_by_fiscal_year(returns).items():
        centered = values - values.mean()
        rows[year] = {
            "n_days": len(values),
            "mean": values.mean(),
            "var": np.mean(centered**2),
            "mu3": np.mean(centered**3),
            "mu4": np.mean(centered**4),
            "mad": np.mean(np.abs(centered)),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "fiscal_year"
    return table


def cumulance_decomposition(returns: pd.Series) -> dict[str, float]:
    """Split the pooled fourth cumulant and excess kurtosis into within- and cross-year parts.

    With year weights proportional to days and d_y the deviation of the year mean,
    kappa4_pool = E[kappa4_y] + 3 Var(var_y) + mean terms holds exactly, where the mean
    terms are 4 E[d mu3] + 6 Cov(d^2, var) + E[d^4] - 3 (E[d^2])^2.
    """
    years = year_moments(returns)
    weight = years["n_days"].to_numpy() / years["n_days"].sum()

    def expect(values: np.ndarray) -> float:
        return float(np.sum(weight * values))

    mean, var = years["mean"].to_numpy(), years["var"].to_numpy()
    kappa4 = years["mu4"].to_numpy() - 3.0 * var**2
    deviation = mean - expect(mean)

    values = returns.dropna().to_numpy()
    centered = values - values.mean()
    pooled_var = float(np.mean(centered**2))
    pooled_kappa4 = float(np.mean(centered**4) - 3.0 * pooled_var**2)

    mean_var = expect(var)
    variance_of_var = expect((var - mean_var) ** 2)
    mean_terms = (
        4.0 * expect(deviation * years["mu3"].to_numpy())
        + 6.0 * (expect(deviation**2 * var) - expect(deviation**2) * mean_var)
        + expect(deviation**4)
        - 3.0 * expect(deviation**2) ** 2
    )
    within = expect(kappa4)
    between = 3.0 * variance_of_var
    assert np.isclose(pooled_kappa4, within + between + mean_terms, rtol=1e-8)

    c2 = variance_of_var / mean_var**2
    kappa_tilde = within / expect(var**2)
    pooled_kurtosis = pooled_kappa4 / pooled_var**2
    annual_kurtosis = float(np.mean(kappa4 / var**2))
    return {
        "pooled_kappa4": pooled_kappa4,
        "within_kappa4": within,
        "between_kappa4": between,
        "mean_terms": mean_terms,
        "mean_terms_share": abs(mean_terms) / pooled_kappa4,
        "c2": c2,
        "kappa_tilde": kappa_tilde,
        "pooled_excess_kurtosis": pooled_kurtosis,
        "approximation": kappa_tilde * (1.0 + c2) + 3.0 * c2,
        "direct_term": 3.0 * c2,
        "amplification_term": kappa_tilde * c2,
        "annual_mean_excess_kurtosis": annual_kurtosis,
    }


def pooled_geary_bound(returns: pd.Series) -> dict[str, float]:
    """Pooled Geary bound, its within-year approximation and the annual average bound."""
    years = year_moments(returns)
    weight = years["n_days"] / years["n_days"].sum()
    pooled = lepto_regression(returns.dropna().to_numpy())
    mean_mad = float(np.sum(weight * years["mad"]))
    mean_var = float(np.sum(weight * years["var"]))
    return {
        "pooled_lr2": pooled["lr2"],
        "pooled_bound": 1.0 - pooled["geary"] ** 2,
        "within_year_bound": 1.0 - mean_mad**2 / mean_var,
        "annual_average_bound": float(np.mean(1.0 - years["mad"] ** 2 / years["var"])),
    }
