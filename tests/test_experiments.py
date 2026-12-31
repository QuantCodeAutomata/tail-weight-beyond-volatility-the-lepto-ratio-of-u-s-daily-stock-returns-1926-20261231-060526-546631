"""Experiment workflows on a ten-year slice of the French factor data and small simulations."""

import numpy as np
import pandas as pd
import pytest

from exp import exp1, exp2, exp3, exp4, exp5, exp6, exp7

N_SAMPLES = 1000


@pytest.mark.market_data
def test_exp1_annual_lepto_ratios(market_slice: pd.Series) -> None:
    result = exp1.run(market_slice)
    sample = result["sample"]
    assert sample["fiscal_years"] == 10
    assert sample["years_matching_sklearn_tree"] == 10
    assert sample["pooled_lr2"] > result["annual"]["lr2"].median()
    assert result["annual"].loc[1987, "p_star"] < 0.1
    moments = result["moment_convention"].set_index("estimator")["max"]
    assert moments["bias-corrected"] > moments["1/n moment ratios"]


def test_exp2_simulations() -> None:
    large = exp2.lemma1_large_samples(200_000, 2)
    assert large["lr2"].mean() == pytest.approx(1 - 2 / np.pi, abs=0.004)
    assert large["p_star"].mean() == pytest.approx(0.5, abs=0.03)
    bias, _, checks = exp2.finite_sample_bias((100, 250), N_SAMPLES)
    assert bias["mean_lr2"].is_monotonic_increasing
    checks += exp2.non_gaussian_checks(250, N_SAMPLES)
    for check in checks:
        assert max(value for key, value in check.items() if key.startswith("max_")) <= 1e-12
    assert exp2.mean_split_check(250, 200)["max_b0_identity_error"] < 1e-12
    population = exp2.population_values(200_000).set_index("distribution")["lr2"]
    assert population["uniform"] < population["student_t"] < population["laplace"]


@pytest.mark.market_data
def test_exp3_determinants(market_slice: pd.Series) -> None:
    result = exp3.run(market_slice, mapping_draws=100_000)
    table = result["table2"].set_index("variable")
    assert table.loc["1 - G^2", "r2"] > table.loc["calendar year", "r2"]
    assert result["geary_regression"]["slope"] > 0
    sensitivity = result["crash_sensitivity"]
    assert sensitivity["excess_kurtosis_fall"] > sensitivity["lr2_fall"] > 0


@pytest.mark.market_data
def test_exp4_garch_standardization(market_slice: pd.Series) -> None:
    result = exp4.run(market_slice, N_SAMPLES)
    table = result["table3"].set_index("series")
    for model in ("GARCH-normal", "GJR-t"):
        assert table.loc[model, "mean_lr2"] < table.loc["raw", "mean_lr2"]
        assert 0 < table.loc[model, "share_removed"] < 1
    crash = result["crash_day"].set_index("model")
    assert (crash["z"] < -4).all()
    assert (crash["forecast_volatility"] < abs(crash["return"]) / 4).all()


@pytest.mark.market_data
def test_exp5_alternative_filters(market_slice: pd.Series) -> None:
    result = exp5.run(market_slice, N_SAMPLES)
    table = result["table3"].set_index("series")
    assert set(table.index) == {"raw", "GARCH-normal", "GJR-t", "EWMA", "Rolling 21-day"}
    assert (table["excess"] > 0).all()
    noise = result["noise_check"].set_index("series")["excess"]
    assert noise["unfiltered"] < noise["EWMA"] < noise["Rolling 21-day"]
    variants = result["mean_convention"].set_index("series")["mean_lr2"]
    assert len(variants) == 5
    assert variants["EWMA, zero mean"] == pytest.approx(table.loc["EWMA", "mean_lr2"])


@pytest.mark.market_data
def test_exp6_model_null(market_slice: pd.Series) -> None:
    result = exp6.run(market_slice, N_SAMPLES, N_SAMPLES)
    test = result["null_test"].iloc[0]
    assert test["rejections"] == test["too_fat"] + test["too_thin"]
    table = result["table4"]
    held = table[table["method"] != "re-estimated"]
    constrained = held[held["persistence"] != "fitted"]
    assert constrained["half_life"].is_monotonic_decreasing
    assert (constrained["loglikelihood_change"] < 0).all()
    assert result["decades"]["count"].sum() == 10


@pytest.mark.market_data
def test_exp7_pooled(market_slice: pd.Series) -> None:
    result = exp7.run(market_slice, N_SAMPLES)
    pooled = result["pooled"].set_index("series")
    assert pooled.loc["raw", "lr2"] > pooled.loc["GJR-t", "lr2"]
    assert pooled.loc["raw", "z"] > pooled.loc["GJR-t", "z"]
    cumulance = result["cumulance"].iloc[0]
    assert cumulance["between_kappa4"] > 0
