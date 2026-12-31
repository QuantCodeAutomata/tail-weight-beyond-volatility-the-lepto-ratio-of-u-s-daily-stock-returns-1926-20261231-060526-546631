"""Simulated null distributions (Sections 4 and 7), tests against them and verdicts."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from data.generate_synthetic import draw_samples
from src.inference import (
    null_test_summary,
    paired_tests,
    pooled_z,
    two_sided_p,
    two_sided_summary,
    upper_tail_p,
    year_lengths,
)
from src.report import comparison_row, save_table, verdict
from src.simulation import null_distributions, population_lepto, simulate_lepto

GAUSSIAN_LEPTO = 1 - 2 / np.pi


@pytest.mark.parametrize("distribution", ["normal", "student_t", "laplace"])
def test_unit_variance_draws(distribution: str) -> None:
    draws = draw_samples(distribution, 1_000_000, np.random.default_rng(0), df=6.0)
    assert np.var(draws) == pytest.approx(1.0, abs=0.02)


def test_unknown_distribution_and_bad_df() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        draw_samples("cauchy", 5, rng)
    with pytest.raises(ValueError):
        draw_samples("student_t", 5, rng, df=2.0)


@pytest.mark.parametrize(
    ("distribution", "expected"),
    [("normal", GAUSSIAN_LEPTO), ("uniform", 0.25), ("laplace", 0.5), ("student_t", 0.437)],
)
def test_population_values(distribution: str, expected: float) -> None:
    result = population_lepto(distribution, 500_000, np.random.default_rng(11), df=6.0)
    assert result["lr2"] == pytest.approx(expected, abs=0.006)


def test_small_sample_bias_is_downward() -> None:
    short = simulate_lepto("normal", 100, 4000, np.random.default_rng(1))["lr2"]
    long = simulate_lepto("normal", 250, 4000, np.random.default_rng(2))["lr2"]
    assert short.mean() < long.mean() < GAUSSIAN_LEPTO
    assert long.mean() == pytest.approx(0.3596, abs=0.0015)
    assert long.std() == pytest.approx(0.021, abs=0.0015)


def test_null_streams_depend_on_length_only() -> None:
    first = null_distributions([50, 60], 200)
    second = null_distributions([60, 60, 70], 200)
    np.testing.assert_array_equal(first[60], second[60])
    assert np.all(np.diff(first[50]) >= 0)


def test_p_values() -> None:
    null = np.arange(1, 101) / 100
    assert upper_tail_p(0.96, null) == pytest.approx(0.05)
    assert two_sided_p(0.02, null) == pytest.approx(0.04)
    assert two_sided_p(0.505, null) == 1.0


def test_rejections_and_pooled_z() -> None:
    nulls = {100: np.sort(np.random.default_rng(3).normal(0.36, 0.02, 20_000))}
    years = pd.Index([2000, 2001, 2002, 2003])
    ratios = pd.Series([0.50, 0.36, 0.20, 0.37], index=years)
    lengths = pd.Series(100, index=years)
    one_sided = null_test_summary(ratios, lengths, nulls, (0.05, 0.01))
    assert one_sided["reject_5pct"] == 1
    assert one_sided["binomial_p_5pct"] == pytest.approx(stats.binom.sf(0, 4, 0.05))
    two_sided = two_sided_summary(ratios, lengths, nulls, 0.05)
    assert (two_sided["too_fat"], two_sided["too_thin"]) == (1, 1)
    expected = (ratios.mean() - nulls[100].mean()) / (nulls[100].std(ddof=1) / np.sqrt(4))
    assert pooled_z(ratios, lengths, nulls) == pytest.approx(expected)


def test_paired_tests() -> None:
    raw = pd.Series(np.linspace(0.4, 0.6, 30))
    standardized = raw - np.linspace(0.01, 0.05, 30)
    result = paired_tests(raw, standardized)
    assert result["paired_t"] > 0
    assert result["share_of_years_falling"] == 1.0
    assert result["wilcoxon_p"] < 1e-4
    with pytest.raises(ValueError):
        paired_tests(raw, standardized.iloc[1:])


def test_year_lengths() -> None:
    series = pd.Series(1.0, index=pd.bdate_range("2001-06-25", "2001-07-06"))
    assert year_lengths(series).tolist() == [5, 5]


@pytest.mark.parametrize(
    ("printed", "value", "kind", "expected"),
    [
        ("0.17", 0.1749, "value", "reproduced"),
        ("1.00", 1.09, "value", "reproduced"),
        ("1.00", 1.3, "value", "partially reproduced"),
        ("1.00", 1.6, "value", "not reproduced"),
        ("0.5", -0.5, "value", "not reproduced"),
        ("1976", 1975, "exact", "not reproduced"),
        ("0.0004", 0.0001, "at_most", "reproduced"),
    ],
)
def test_verdicts(printed: str, value: float, kind: str, expected: str) -> None:
    assert verdict(printed, value, kind) == expected
    assert comparison_row("q", printed, value, kind)["verdict"] == expected


def test_results_reject_time_series(tmp_path) -> None:
    series = pd.DataFrame({"x": [1.0]}, index=pd.DatetimeIndex(["2000-01-03"]))
    with pytest.raises(ValueError):
        save_table(series, "series", str(tmp_path))
