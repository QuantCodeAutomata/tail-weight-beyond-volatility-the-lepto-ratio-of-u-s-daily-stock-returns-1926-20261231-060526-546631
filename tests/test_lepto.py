"""The 1-bit lepto-regression (Section 3) and the Geary bound (Lemma 2)."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

from src.lepto import (
    gaussian_between_variance,
    geary_bounds,
    lepto_batch,
    lepto_regression,
    mean_split_variance,
    split_between_variance,
)


def brute_force_between(sample: np.ndarray) -> np.ndarray:
    ordered = np.sort(sample)
    n = ordered.size
    return np.array(
        [k / n * (1 - k / n) * (ordered[k:].mean() - ordered[:k].mean()) ** 2 for k in range(1, n)]
    )


def test_two_point_sample_is_fully_explained() -> None:
    result = lepto_regression(np.array([-1.0, -1.0, 1.0, 1.0]))
    assert result["lr2"] == pytest.approx(0.0, abs=1e-15)
    assert result["p_star"] == 0.5
    assert result["break_point"] == 0.0
    assert (result["left_mean"], result["right_mean"]) == (-1.0, 1.0)


def test_two_observations() -> None:
    assert lepto_regression(np.array([2.0, 5.0]))["lr2"] == pytest.approx(0.0, abs=1e-15)


def test_matches_brute_force_and_uses_population_variance() -> None:
    sample = np.random.default_rng(1).standard_t(4, 257)
    result = lepto_regression(sample)
    brute = brute_force_between(sample)
    np.testing.assert_allclose(split_between_variance(sample), brute)
    assert result["sigma2"] == pytest.approx(np.var(sample))
    assert result["mu2"] == pytest.approx(brute.max())
    assert result["lambda2"] == pytest.approx(np.var(sample) - brute.max())
    assert result["p_star"] == pytest.approx((np.argmax(brute) + 1) / sample.size)


def test_matches_depth_one_regression_tree() -> None:
    sample = np.random.default_rng(2).standard_normal(400)
    tree = DecisionTreeRegressor(max_depth=1).fit(sample[:, None], sample)
    assert lepto_regression(sample)["break_point"] == pytest.approx(tree.tree_.threshold[0], rel=1e-5)


def test_scale_and_shift_invariance() -> None:
    sample = np.random.default_rng(3).laplace(size=300)
    base, moved = lepto_regression(sample), lepto_regression(3.0 * sample - 2.0)
    assert moved["lr2"] == pytest.approx(base["lr2"])
    assert moved["lambda2"] == pytest.approx(9.0 * base["lambda2"])


def test_extreme_observation_is_isolated() -> None:
    sample = np.append(np.random.default_rng(4).standard_normal(250), -30.0)
    result = lepto_regression(sample)
    assert result["p_star"] == pytest.approx(1 / 251)
    assert result["lr2"] < 0.3


def test_batch_rows_equal_single_samples() -> None:
    samples = np.random.default_rng(5).standard_normal((4, 60))
    batch = lepto_batch(samples)
    for i, row in enumerate(samples):
        assert batch["lr2"][i] == pytest.approx(lepto_regression(row)["lr2"])


@pytest.mark.parametrize("n", [5, 21, 250, 5000])
def test_geary_bound_and_mean_split(n: int) -> None:
    rng = np.random.default_rng(n)
    for sample in (rng.standard_normal(n), rng.exponential(size=n), rng.standard_t(3, n)):
        result = lepto_regression(sample)
        first, second = geary_bounds(result["geary"], result["p0"])
        assert -1e-12 <= result["lr2"] <= first + 1e-12 <= second + 2e-12
        b0 = mean_split_variance(sample)
        assert b0 == pytest.approx(
            result["mad"] ** 2 / (4 * result["p0"] * (1 - result["p0"]))
        )
        assert result["mu2"] >= b0 - 1e-12


def test_gaussian_optimum_is_the_mean() -> None:
    grid = np.linspace(-3, 3, 601)
    between = gaussian_between_variance(grid)
    assert grid[np.argmax(between)] == pytest.approx(0.0, abs=1e-12)
    assert between.max() == pytest.approx(2 / np.pi)


@pytest.mark.parametrize("sample", [np.array([]), np.array([1.0]), np.ones(10), np.array([1.0, np.nan, 2.0])])
def test_invalid_samples_raise(sample: np.ndarray) -> None:
    with pytest.raises(ValueError):
        lepto_regression(sample)
