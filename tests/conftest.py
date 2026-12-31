"""Shared fixtures: a synthetic daily series and a cached slice of the French factor data."""

import numpy as np
import pandas as pd
import pytest

from data.data_loader import load_market_excess_returns

# Ten fiscal years around the crash of October 1987.
SLICE_START = "1980-07-01"
SLICE_END = "1990-06-30"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: needs the Fama/French daily factor file")


@pytest.fixture(scope="session")
def market_slice(request: pytest.FixtureRequest) -> pd.Series:
    """Daily Mkt-RF of the test slice; the archive is cached in the pytest cache."""
    cache_dir = str(request.config.cache.mkdir("french"))
    return load_market_excess_returns(SLICE_START, SLICE_END, cache_dir)


@pytest.fixture(scope="session")
def garch_returns() -> pd.Series:
    """Eight years of synthetic GARCH(1,1) returns in percent on business days."""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2000-07-03", "2008-06-30", name="date")
    values = np.empty(len(dates))
    variance = 1.0
    for i, shock in enumerate(rng.standard_normal(len(dates))):
        residual = np.sqrt(variance) * shock
        values[i] = 0.05 + residual
        variance = 0.02 + 0.10 * residual**2 + 0.88 * variance
    return pd.Series(values, index=dates, name="mkt_rf")
