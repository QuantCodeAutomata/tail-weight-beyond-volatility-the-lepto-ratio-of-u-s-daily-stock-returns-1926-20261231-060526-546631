"""Ex-ante volatility filters of Section 7: recursions, timing and constraints."""

import numpy as np
import pandas as pd
import pytest

from src import volatility as v


@pytest.fixture(scope="module")
def gjr_fit(garch_returns: pd.Series) -> v.FilterResult:
    return v.fit_garch(garch_returns, asymmetric=True, student_t=True)


def test_garch_recovers_parameters(garch_returns: pd.Series) -> None:
    fit = v.fit_garch(garch_returns)
    assert fit.params["alpha[1]"] == pytest.approx(0.10, abs=0.04)
    assert fit.params["beta[1]"] == pytest.approx(0.88, abs=0.05)
    assert v.half_life(fit.params) == pytest.approx(np.log(0.5) / np.log(v.persistence(fit.params)))


def test_garch_variance_recursion(garch_returns: pd.Series) -> None:
    fit = v.fit_garch(garch_returns)
    p, variance = fit.params, fit.volatility.to_numpy() ** 2
    residual = garch_returns.to_numpy() - p["mu"]
    expected = p["omega"] + p["alpha[1]"] * residual[:-1] ** 2 + p["beta[1]"] * variance[:-1]
    np.testing.assert_allclose(variance[1:], expected, rtol=1e-8)
    np.testing.assert_allclose(fit.standardized, residual / fit.volatility, rtol=1e-8)


def test_filters_use_past_information_only(garch_returns: pd.Series) -> None:
    shocked = garch_returns.copy()
    day = shocked.index[500]
    shocked.loc[day] = -20.0
    for apply in (v.ewma_filter, v.rolling_filter):
        before, after = apply(garch_returns), apply(shocked)
        pd.testing.assert_series_equal(before.volatility.loc[:day], after.volatility.loc[:day])
        assert after.volatility.iloc[after.volatility.index.get_loc(day) + 1] > before.volatility.iloc[
            before.volatility.index.get_loc(day) + 1
        ]


def test_fitted_volatility_does_not_react_to_same_day(garch_returns: pd.Series) -> None:
    fit = v.fit_garch(garch_returns, asymmetric=True, student_t=True)
    refit = v.constrained_gjr_t(garch_returns, fit, v.persistence(fit.params))
    np.testing.assert_allclose(refit.volatility, fit.volatility, rtol=1e-6)


def test_ewma_recursion(garch_returns: pd.Series) -> None:
    variance = v.ewma_filter(garch_returns).volatility.to_numpy() ** 2
    expected = 0.94 * variance[:-1] + 0.06 * garch_returns.to_numpy()[:-1] ** 2
    np.testing.assert_allclose(variance[1:], expected, rtol=1e-10)


def test_rolling_filter_window(garch_returns: pd.Series) -> None:
    result = v.rolling_filter(garch_returns, window=21)
    assert len(result.standardized) == len(garch_returns) - 21
    assert result.volatility.iloc[0] == pytest.approx(np.std(garch_returns.iloc[:21]))
    with pytest.raises(ValueError):
        v.rolling_filter(garch_returns, window=1)


@pytest.mark.parametrize("target", [0.95, 0.90])
def test_constrained_fits(garch_returns: pd.Series, gjr_fit: v.FilterResult, target: float) -> None:
    held = v.constrained_gjr_t(garch_returns, gjr_fit, target)
    refit = v.refit_constrained_gjr_t(garch_returns, gjr_fit, target)
    for result in (held, refit):
        assert v.persistence(result.params) == pytest.approx(target)
    long_run = gjr_fit.params["omega"] / (1 - v.persistence(gjr_fit.params))
    assert held.params["omega"] / (1 - target) == pytest.approx(long_run)
    assert held.loglikelihood <= refit.loglikelihood + 1e-6 <= gjr_fit.loglikelihood + 1e-3


def test_constrained_persistence_bounds(garch_returns: pd.Series, gjr_fit: v.FilterResult) -> None:
    with pytest.raises(ValueError):
        v.constrained_gjr_t(garch_returns, gjr_fit, 1.0)
