"""Gaussian benchmark, finite-sample bias, and the Geary bound: Monte Carlo verification of Lemmas 1 and 2.

Reproduces the constants of Sections 3, 4.1 and 4.2 and the analytical check of Appendix A.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import draw_samples
from src import config
from src.lepto import (
    gaussian_between_variance,
    geary_bounds,
    lepto_regression,
    mean_split_variance,
)
from src.report import comparison_row, save_comparison, save_figure, save_table
from src.simulation import population_lepto, simulate_lepto

# Printed population lepto ratios of Section 3.
POPULATION_PAPER = {"uniform": "0.25", "student_t": "0.437", "laplace": "0.500"}
# Largest numerical violation of an exact inequality attributable to floating point.
FLOAT_TOLERANCE = "1e-12"


def geary_check(distribution: str, length: int, stats: dict[str, np.ndarray]) -> dict[str, object]:
    """Largest violations of the two inequalities of Lemma 2 over simulated samples."""
    first, second = geary_bounds(stats["geary"], stats["p0"])
    return {
        "distribution": distribution,
        "length": length,
        "samples": len(stats["lr2"]),
        "max_lr2_minus_first_bound": float(np.max(stats["lr2"] - first)),
        "max_first_minus_second_bound": float(np.max(first - second)),
        "min_lr2": float(np.min(stats["lr2"])),
        "mean_gap_to_first_bound": float(np.mean(first - stats["lr2"])),
    }


def lemma1_large_samples(draws: int, repetitions: int) -> pd.DataFrame:
    """Lepto-regression of large N(0,1) samples (Lemma 1), one row per sample."""
    rows = [
        {
            "repetition": i,
            **population_lepto("normal", draws, np.random.default_rng([config.SEED, 1, i])),
        }
        for i in range(repetitions)
    ]
    return pd.DataFrame(rows)


def finite_sample_bias(
    lengths: tuple[int, ...], n_samples: int
) -> tuple[pd.DataFrame, dict[int, np.ndarray], list[dict[str, object]]]:
    """Mean and sd of the sample lepto ratio of N(0,1) samples of each length (Section 4.1)."""
    rows, ratios, checks = [], {}, []
    for length in lengths:
        rng = np.random.default_rng([config.SEED, 2, length])
        stats = simulate_lepto("normal", length, n_samples, rng, keys=("lr2", "geary", "p0"))
        ratios[length] = stats["lr2"]
        rows.append(
            {
                "length": length,
                "samples": n_samples,
                "mean_lr2": float(stats["lr2"].mean()),
                "sd_lr2": float(stats["lr2"].std(ddof=1)),
                "bias": float(stats["lr2"].mean() - (1 - 2 / np.pi)),
            }
        )
        checks.append(geary_check("normal", length, stats))
    return pd.DataFrame(rows), ratios, checks


def population_values(draws: int) -> pd.DataFrame:
    """Lepto ratios of one large sample of each non-Gaussian distribution (Section 3)."""
    rows = []
    for number, distribution in enumerate(POPULATION_PAPER):
        rng = np.random.default_rng([config.SEED, 3, number])
        df = config.POPULATION_T_DF if distribution == "student_t" else None
        rows.append({"distribution": distribution, "draws": draws, **population_lepto(distribution, draws, rng, df)})
    return pd.DataFrame(rows)


def non_gaussian_checks(length: int, n_samples: int) -> list[dict[str, object]]:
    """Lemma 2 over many finite samples of the non-Gaussian distributions."""
    checks = []
    for number, distribution in enumerate(POPULATION_PAPER):
        rng = np.random.default_rng([config.SEED, 4, number])
        df = config.POPULATION_T_DF if distribution == "student_t" else None
        stats = simulate_lepto(distribution, length, n_samples, rng, df, keys=("lr2", "geary", "p0"))
        checks.append(geary_check(distribution, length, stats))
    return checks


def mean_split_check(length: int, n_samples: int) -> dict[str, float]:
    """B_0 = MAD^2 / (4 p0 (1 - p0)) >= MAD^2 and the optimal split explains at least B_0."""
    rng = np.random.default_rng([config.SEED, 5])
    identity_error, excess_over_mad, excess_over_b0 = 0.0, np.inf, np.inf
    for sample in draw_samples("normal", (n_samples, length), rng):
        stats = lepto_regression(sample)
        b0 = mean_split_variance(sample)
        identity = stats["mad"] ** 2 / (4 * stats["p0"] * (1 - stats["p0"]))
        identity_error = max(identity_error, abs(b0 - identity))
        excess_over_mad = min(excess_over_mad, b0 - stats["mad"] ** 2)
        excess_over_b0 = min(excess_over_b0, stats["mu2"] - b0)
    return {
        "samples": n_samples,
        "length": length,
        "max_b0_identity_error": identity_error,
        "min_b0_minus_mad2": float(excess_over_mad),
        "min_optimal_minus_b0": float(excess_over_b0),
    }


def analytical_check() -> dict[str, float]:
    """Grid maximization of the Gaussian between-child variance B(z) (Appendix A)."""
    grid = np.linspace(-config.LEMMA1_GRID_HALF_WIDTH, config.LEMMA1_GRID_HALF_WIDTH, config.LEMMA1_GRID_POINTS)
    between = gaussian_between_variance(grid)
    best = int(np.argmax(between))
    return {
        "argmax_z": float(grid[best]),
        "max_between": float(between[best]),
        "lr2": float(1 - between[best]),
        "local_maxima": int(np.sum((between[1:-1] > between[:-2]) & (between[1:-1] >= between[2:]))),
    }


def plot_bias(ratios: dict[int, np.ndarray]) -> None:
    """Sampling distributions of the Gaussian lepto ratio by sample length."""
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for length, values in ratios.items():
        axis.hist(values, bins=80, density=True, histtype="step", label=f"n = {length}")
    axis.axvline(1 - 2 / np.pi, color="black", linestyle="--", label="population 1 - 2/pi")
    axis.set_xlabel("Sample lepto ratio")
    axis.set_ylabel("Density")
    axis.set_title("Sampling distribution of the lepto ratio of N(0,1) samples")
    axis.legend()
    save_figure(figure, "exp2_finite_sample_bias")


def main() -> None:
    """Run all simulations and save their aggregates."""
    large = lemma1_large_samples(config.LEMMA1_DRAWS, config.LEMMA1_REPETITIONS)
    analytic = analytical_check()
    bias, ratios, checks = finite_sample_bias(config.BIAS_CONVERGENCE_LENGTHS, config.BIAS_SAMPLES)
    population = population_values(config.POPULATION_DRAWS)
    checks += non_gaussian_checks(config.BIAS_LENGTH_PAPER, config.BIAS_SAMPLES)
    geary = pd.DataFrame(checks)
    mean_split = mean_split_check(config.BIAS_LENGTH_PAPER, config.BIAS_SAMPLES)

    child = np.sqrt(2 / np.pi)
    by_length = bias.set_index("length")
    by_distribution = population.set_index("distribution")
    rows = [
        comparison_row("Gaussian population lepto ratio", "0.3634", large["lr2"].mean()),
        comparison_row("Gaussian optimal left share p*", "0.5", large["p_star"].mean()),
        comparison_row("Gaussian right child mean", f"{child:.4f}", large["right_mean"].mean()),
        comparison_row("Gaussian left child mean", f"{-child:.4f}", large["left_mean"].mean()),
        comparison_row("Gaussian Geary ratio G", f"{child:.3f}", large["geary"].mean()),
        comparison_row("Gaussian 1 - G^2 (bound attained)", "0.3634", 1 - large["geary"].mean() ** 2),
        comparison_row("Appendix A argmax of B(z)", "0.000", analytic["argmax_z"]),
        comparison_row("Mean lepto ratio, n = 250", "0.3596", by_length.loc[config.BIAS_LENGTH_PAPER, "mean_lr2"]),
        comparison_row("Sd of lepto ratio, n = 250", "0.021", by_length.loc[config.BIAS_LENGTH_PAPER, "sd_lr2"]),
        comparison_row("Mean lepto ratio, n = 100", "0.353", by_length.loc[config.BIAS_LENGTH_SMALL, "mean_lr2"]),
        *(
            comparison_row(f"Population lepto ratio, {name}", printed, by_distribution.loc[name, "lr2"])
            for name, printed in POPULATION_PAPER.items()
        ),
        comparison_row(
            "Largest violation of lR^2 <= first Geary bound",
            FLOAT_TOLERANCE,
            geary["max_lr2_minus_first_bound"].max(),
            "at_most",
        ),
        comparison_row(
            "Largest violation of first <= second Geary bound",
            FLOAT_TOLERANCE,
            geary["max_first_minus_second_bound"].max(),
            "at_most",
        ),
    ]
    save_table(large, "exp2_lemma1")
    save_table(pd.DataFrame([analytic]), "exp2_appendix_a")
    save_table(bias, "exp2_finite_sample_bias")
    save_table(population, "exp2_population")
    save_table(geary, "exp2_geary_bound")
    save_table(pd.DataFrame([mean_split]), "exp2_mean_split")
    plot_bias(ratios)
    print(analytic, mean_split, bias.to_string(index=False), geary.to_string(index=False), sep="\n")
    save_comparison(rows, "exp2")


if __name__ == "__main__":
    main()
