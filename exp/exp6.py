"""Does tail shape vary over time? Testing GJR-GARCH-t standardized residuals against the model's own Student-t(5.94) null, and constrained half-life refits.

Reproduces the two-sided tests and decade means of Sections 7-8 and Table 4.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_market_excess_returns
from src import config
from src.annual import annual_lepto_ratios
from src.inference import two_sided_summary, year_lengths
from src.report import comparison_row, save_comparison, save_figure, save_table, table_comparisons
from src.simulation import null_distributions, population_lepto
from src.volatility import (
    constrained_gjr_t,
    fit_garch,
    half_life,
    refit_constrained_gjr_t,
)

# Section 7: quantity -> printed value.
NULL_TEST_PAPER = {
    "rejections": "22",
    "too_fat": "10",
    "too_thin": "12",
    "binomial_p": "4e-9",
    "mean_lr2": "0.4224",
    "null_mean": "0.4296",
    "pooled_z": "-2.1",
}
POPULATION_PAPER = "0.438"
DECADE_PAPER = {1940: "0.495", 1970: "0.383"}
# Table 4: target persistence -> (half-life, log-likelihood change, too fat, too thin).
TABLE4_PAPER = {
    "fitted": ("64", "0", "10", "12"),
    "0.98": ("34", "-56", "9", "12"),
    "0.95": ("13.5", "-447", "7", "12"),
    "0.9": ("6.6", "-1017", "6", "12"),
}
TABLE4_COLUMNS = ("half_life", "loglikelihood_change", "too_fat", "too_thin")


def decade_means(ratios: pd.Series) -> pd.DataFrame:
    """Mean standardized lepto ratio by decade of the fiscal year's starting year."""
    means = ratios.groupby(10 * (ratios.index // 10)).agg(["mean", "count"])
    return means.rename_axis("decade").reset_index()


def seed_sensitivity(
    ratios: dict[str, pd.Series],
    lengths: pd.Series,
    n_samples: int,
    precision_samples: int,
    seeds: tuple[int, ...] = config.T_NULL_SENSITIVITY_SEEDS,
) -> pd.DataFrame:
    """Too-fat and too-thin counts of each persistence under re-simulated t nulls."""
    rows = []
    draws = [(seed, n_samples) for seed in seeds] + [(config.SEED, precision_samples)]
    for seed, n_samples in draws:
        nulls = null_distributions(lengths, n_samples, "student_t", config.T_NULL_DF_PAPER, seed)
        for label, series in ratios.items():
            counts = two_sided_summary(series, lengths, nulls, config.T_NULL_LEVEL)
            rows.append(
                {
                    "seed": seed,
                    "null_samples": n_samples,
                    "persistence": label,
                    "too_fat": counts["too_fat"],
                    "too_thin": counts["too_thin"],
                }
            )
    return pd.DataFrame(rows)


def plot_annual_ratios(
    raw: pd.Series, standardized: pd.Series, gaussian_mean: float, t_mean: float
) -> None:
    """Figure 3: annual lepto ratio of raw and standardized returns with both null means."""
    figure, axis = plt.subplots(figsize=(11, 4.5))
    axis.plot(raw.index, raw, marker="o", markersize=3, label="raw returns")
    axis.plot(standardized.index, standardized, marker="o", markersize=3, label="GJR-GARCH-t standardized")
    axis.axhline(gaussian_mean, color="grey", linestyle="--", label=f"Gaussian null mean {gaussian_mean:.3f}")
    axis.axhline(t_mean, color="black", linestyle=":", label=f"t({config.T_NULL_DF_PAPER}) null mean {t_mean:.3f}")
    axis.set(title="Annual lepto ratio", xlabel="fiscal year (starting year)", ylabel="lepto ratio")
    axis.legend()
    save_figure(figure, "exp6_figure3_annual_ratios")


def run(
    returns: pd.Series,
    n_samples: int = config.NULL_SAMPLES,
    precision_samples: int = config.T_NULL_PRECISION_SAMPLES,
) -> dict[str, pd.DataFrame]:
    """Test the fitted and the constrained GJR-GARCH-t residuals against the t null."""
    fitted = fit_garch(returns, asymmetric=True, student_t=True)
    ratios = annual_lepto_ratios(fitted.standardized)
    lengths = year_lengths(fitted.standardized)
    nulls = null_distributions(lengths, n_samples, "student_t", config.T_NULL_DF_PAPER)

    test = two_sided_summary(ratios, lengths, nulls, config.T_NULL_LEVEL)
    population = population_lepto(
        "student_t", config.POPULATION_DRAWS, np.random.default_rng(config.SEED), config.T_NULL_DF_PAPER
    )
    test["population_lr2"] = population["lr2"]
    test["fitted_nu"] = fitted.params["nu"]

    fits = {("fitted", "fitted"): fitted}
    for target in config.CONSTRAINED_PERSISTENCE:
        fits[(f"{target:g}", "long-run variance held")] = constrained_gjr_t(returns, fitted, target)
        fits[(f"{target:g}", "re-estimated")] = refit_constrained_gjr_t(returns, fitted, target)
    rows, held_ratios = [], {}
    for (label, method), fit in fits.items():
        fit_ratios = annual_lepto_ratios(fit.standardized)
        if method != "re-estimated":
            held_ratios[label] = fit_ratios
        counts = two_sided_summary(fit_ratios, lengths, nulls, config.T_NULL_LEVEL)
        rows.append(
            {
                "persistence": label,
                "method": method,
                "half_life": half_life(fit.params),
                "loglikelihood_change": fit.loglikelihood - fitted.loglikelihood,
                "too_fat": counts["too_fat"],
                "too_thin": counts["too_thin"],
                "mean_lr2": counts["mean_lr2"],
                **fit.params,
            }
        )
    return {
        "null_test": pd.DataFrame([test]),
        "decades": decade_means(ratios),
        "table4": pd.DataFrame(rows),
        "seed_sensitivity": seed_sensitivity(held_ratios, lengths, n_samples, precision_samples),
    }


def comparison_rows(result: dict[str, pd.DataFrame]) -> list[dict[str, object]]:
    """Section 7 test statistics, decade means and Table 4 next to their replications."""
    test = result["null_test"].iloc[0]
    rows = [comparison_row(f"t null: {key}", value, test[key]) for key, value in NULL_TEST_PAPER.items()]
    rows.append(comparison_row("t(5.94) population lepto ratio", POPULATION_PAPER, test["population_lr2"]))
    decades = result["decades"].set_index("decade")
    rows += [
        comparison_row(f"{decade}s mean ratio", value, decades.loc[decade, "mean"])
        for decade, value in DECADE_PAPER.items()
    ]
    main_rows = result["table4"][result["table4"]["method"] != "re-estimated"]
    paper = {
        label: {column: (value, "value") for column, value in zip(TABLE4_COLUMNS, values, strict=True)}
        for label, values in TABLE4_PAPER.items()
    }
    too_fat = main_rows.sort_values("half_life", ascending=False)["too_fat"]
    rows += table_comparisons(main_rows, "persistence", paper, "Table 4 persistence")
    rows.append(
        comparison_row(
            "Table 4: too-fat count never rises as the half-life shortens (1 = holds)",
            "1", int(too_fat.is_monotonic_decreasing), "exact",
        )
    )
    rows.append(
        comparison_row(
            "Table 4: too-thin count is the same at every half-life (1 = holds)",
            "1", int(main_rows["too_thin"].nunique() == 1), "exact",
        )
    )
    return rows


def main() -> None:
    """Run the experiment on the full sample and save its aggregates and Figure 3."""
    returns = load_market_excess_returns()
    result = run(returns)
    standardized = fit_garch(returns, asymmetric=True, student_t=True).standardized
    gaussian = null_distributions(year_lengths(returns), config.NULL_SAMPLES)
    plot_annual_ratios(
        annual_lepto_ratios(returns),
        annual_lepto_ratios(standardized),
        float(np.mean([gaussian[n].mean() for n in year_lengths(returns)])),
        float(result["null_test"]["null_mean"].iloc[0]),
    )
    for name, table in result.items():
        save_table(table, f"exp6_{name}")
    save_comparison(comparison_rows(result), "exp6")


if __name__ == "__main__":
    main()
