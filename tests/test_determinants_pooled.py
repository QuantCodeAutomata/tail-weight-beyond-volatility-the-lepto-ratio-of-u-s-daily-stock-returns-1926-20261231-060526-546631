"""Cross-year analyses of Section 6 and the pooled decompositions of Section 8."""

import numpy as np
import pandas as pd
import pytest

from src.annual import annual_statistics
from src.determinants import (
    crash_sensitivity,
    geary_regression,
    scale_invariance,
    split_geometry,
    t_degrees_of_freedom,
    univariate_table,
)
from src.pooled import cumulance_decomposition, pooled_geary_bound, year_moments


@pytest.fixture(scope="module")
def mixed_returns() -> pd.Series:
    """Twenty years of Student-t returns whose scale changes from year to year."""
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("1975-07-01", "1995-06-30", name="date")
    scales = np.exp(rng.normal(0.0, 0.6, 20))
    years = dates.year - (dates.month < 7).astype(int) - 1975
    return pd.Series(scales[years] * rng.standard_t(6, len(dates)), index=dates, name="mkt_rf")


def test_scale_invariance_of_annual_lepto_variance(mixed_returns: pd.Series) -> None:
    result = scale_invariance(annual_statistics(mixed_returns))
    assert result["correlation"] > 0.95
    assert result["log_slope"] == pytest.approx(1.0, abs=0.1)
    assert 0.3 < result["origin_slope"] < 0.6


def test_table2_and_geary_regression(mixed_returns: pd.Series) -> None:
    annual = annual_statistics(mixed_returns)
    table = univariate_table(annual).set_index("variable")
    assert len(table) == 10
    assert table["r2"].between(0, 1).all()
    np.testing.assert_allclose(table["r2"], table["pearson_r"] ** 2, rtol=1e-8)
    assert table.loc["1 - G^2", "pearson_r"] > 0.5
    result = geary_regression(annual)
    assert result["max_overshoot"] < 0.01


def test_split_geometry_counts(mixed_returns: pd.Series) -> None:
    annual = annual_statistics(mixed_returns)
    result = split_geometry(annual)
    assert result["years_break_below_mean"] == (annual["break_point"] < annual["mean"]).sum()
    assert result["lowest_p_star"] == annual["p_star"].min()


def test_crash_day_drives_kurtosis_more_than_lepto(mixed_returns: pd.Series) -> None:
    crashed = mixed_returns.copy()
    crashed.loc["1987-10-19"] = -8.0 * mixed_returns.loc["1987-07-01":"1988-06-30"].std()
    result = crash_sensitivity(crashed)
    assert result["excess_kurtosis_fall"] > result["geary_bound_fall"] > 0
    assert result["excess_kurtosis_fall"] > abs(result["lr2_fall"])
    with pytest.raises(ValueError):
        crash_sensitivity(mixed_returns, "1987-10-18")


def test_student_t_degrees_of_freedom() -> None:
    assert t_degrees_of_freedom(6.0) == 6.0
    assert t_degrees_of_freedom(3.0) == float("inf")


def test_cumulance_identity(mixed_returns: pd.Series) -> None:
    result = cumulance_decomposition(mixed_returns)
    total = result["within_kappa4"] + result["between_kappa4"] + result["mean_terms"]
    assert result["pooled_kappa4"] == pytest.approx(total)
    centered = mixed_returns - mixed_returns.mean()
    assert result["pooled_kappa4"] == pytest.approx(
        np.mean(centered**4) - 3 * np.mean(centered**2) ** 2
    )
    assert result["between_kappa4"] > 0
    assert result["approximation"] == pytest.approx(result["pooled_excess_kurtosis"], rel=0.1)


def test_pooled_geary_bound(mixed_returns: pd.Series) -> None:
    result = pooled_geary_bound(mixed_returns)
    assert result["pooled_lr2"] <= result["pooled_bound"] + 1e-12
    assert result["within_year_bound"] > result["annual_average_bound"] - 0.05
    assert year_moments(mixed_returns)["n_days"].sum() == len(mixed_returns)
