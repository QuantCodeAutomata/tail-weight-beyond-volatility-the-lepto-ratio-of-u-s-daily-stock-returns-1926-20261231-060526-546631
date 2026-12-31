import pandas as pd
import pytest

from src.report import comparison_row, save_table, verdict


@pytest.mark.parametrize(
    "printed, value, kind, expected",
    [
        ("0.17", 0.1749, "value", "reproduced"),
        ("100", 109.0, "value", "reproduced"),
        ("100", 120.0, "value", "partially reproduced"),
        ("100", 151.0, "value", "not reproduced"),
        ("-0.5", 0.5, "value", "not reproduced"),
        ("1976", 1975, "exact", "not reproduced"),
        ("0.0004", 0.0001, "at_most", "reproduced"),
        ("4e-9", 3.9e-9, "value", "reproduced"),
    ],
)
def test_verdict_thresholds(printed, value, kind, expected):
    assert verdict(printed, value, kind) == expected


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError):
        comparison_row("q", "1", 1.0, "other")


def test_dated_series_cannot_be_saved(tmp_path):
    series = pd.DataFrame({"r": [1.0]}, index=pd.DatetimeIndex(["2000-01-03"]))
    with pytest.raises(ValueError):
        save_table(series, "x", str(tmp_path))
    annual = pd.DataFrame({"r": [1.0]}, index=pd.Index([2000], name="fiscal_year"))
    with pytest.raises(ValueError):
        save_table(annual, "x", str(tmp_path))
