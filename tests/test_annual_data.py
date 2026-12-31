"""Fiscal-year partition, annual statistics and the parser of the French factor file."""

import numpy as np
import pandas as pd
import pytest

from data.data_loader import DataLoadError, parse_french_daily
from src.annual import annual_statistics, fiscal_year, split_by_fiscal_year, summary_table

SAMPLE_FILE = """This file was created from a database.

,Mkt-RF,SMB,HML,RF
19260701,    0.09,   -0.25,   -0.27,    0.01
19260702,    0.45,   -0.33,   -0.06,    0.01

Copyright
"""


def test_parse_french_daily() -> None:
    table = parse_french_daily(SAMPLE_FILE)
    assert list(table.columns) == ["mkt_rf", "smb", "hml", "rf"]
    assert table.index[0] == pd.Timestamp("1926-07-01")
    assert table["mkt_rf"].tolist() == [0.09, 0.45]


@pytest.mark.parametrize(
    "text",
    ["", ",Mkt-RF,SMB,HML,RF\n", SAMPLE_FILE.replace("0.45", "-99.99"), SAMPLE_FILE.replace("SMB", "XYZ")],
)
def test_parse_rejects_bad_files(text: str) -> None:
    with pytest.raises(DataLoadError):
        parse_french_daily(text)


def test_fiscal_year_runs_july_to_june() -> None:
    dates = pd.to_datetime(["1987-06-30", "1987-07-01", "1987-10-19", "1988-06-30"])
    assert fiscal_year(pd.DatetimeIndex(dates)).tolist() == [1986, 1987, 1987, 1987]


def test_annual_statistics_and_summary(garch_returns: pd.Series) -> None:
    annual = annual_statistics(garch_returns)
    assert annual.index.tolist() == list(range(2000, 2008))
    assert annual["n_days"].sum() == len(garch_returns)
    first = split_by_fiscal_year(garch_returns)[2000]
    assert annual.loc[2000, "sigma2"] == pytest.approx(np.var(first))
    assert annual.loc[2000, "kurtosis"] == pytest.approx(annual.loc[2000, "excess_kurtosis"] + 3)
    assert ((annual["lr2"] > 0) & (annual["lr2"] <= annual["geary_bound"] + 0.01)).all()
    table = summary_table(annual).set_index("statistic")
    assert table.loc["Lepto ratio", "min"] == annual["lr2"].min()
    assert table.loc["Lepto ratio", "max_year"] == annual["lr2"].idxmax()
