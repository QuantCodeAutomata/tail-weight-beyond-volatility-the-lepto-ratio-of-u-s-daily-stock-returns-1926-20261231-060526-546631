"""Ex-ante GARCH(1,1)-normal and GJR-GARCH-t standardization: how much of the within-year lepto excess does volatility clustering remove?

Reproduces the estimates of Section 7, the standardization of 19 October 1987 and the
raw, GARCH-normal and GJR-t rows of Table 3 with their tests against Gaussian nulls.
"""

import numpy as np
import pandas as pd

from data.data_loader import load_market_excess_returns
from src import config
from src.inference import filter_table
from src.paper_table3 import TABLE3_PAPER
from src.report import comparison_row, save_comparison, save_table, table_comparisons
from src.volatility import FilterResult, fit_garch, half_life, persistence

SERIES = ("raw", "GARCH-normal", "GJR-t")
# Section 7 estimates: model -> quantity -> printed value.
ESTIMATES_PAPER = {
    "GARCH-normal": {
        "mu": "0.0562", "omega": "0.0137", "alpha[1]": "0.105", "beta[1]": "0.884",
        "persistence": "0.989", "half_life": "62", "long_run_variance": "1.22",
        "long_run_volatility": "1.11",
    },
    "GJR-t": {
        "omega": "0.0108", "alpha[1]": "0.037", "gamma[1]": "0.117", "beta[1]": "0.894",
        "nu": "5.94", "half_life": "64",
    },
}
# 19 October 1987: model -> (forecast volatility in %, standardized return).
CRASH_PAPER = {"GARCH-normal": ("2.1", "-8.4"), "GJR-t": ("2.5", "-7.0")}
CRASH_RETURN_PAPER = "-17.4"


def fit_models(returns: pd.Series) -> dict[str, FilterResult]:
    """The two maximum-likelihood filters of Section 7, fitted on the whole series."""
    return {
        "GARCH-normal": fit_garch(returns),
        "GJR-t": fit_garch(returns, asymmetric=True, student_t=True),
    }


def estimate_table(fits: dict[str, FilterResult]) -> pd.DataFrame:
    """Parameters, persistence, half-life, long-run variance and log-likelihood per model."""
    rows = []
    for name, fit in fits.items():
        long_run = fit.params["omega"] / (1.0 - persistence(fit.params))
        rows.append(
            {
                "model": name,
                **fit.params,
                "persistence": persistence(fit.params),
                "half_life": half_life(fit.params),
                "long_run_variance": long_run,
                "long_run_volatility": float(np.sqrt(long_run)),
                "loglikelihood": fit.loglikelihood,
            }
        )
    return pd.DataFrame(rows)


def crash_day_table(returns: pd.Series, fits: dict[str, FilterResult]) -> pd.DataFrame:
    """Return, ex-ante volatility forecast and standardized return of the 1987 crash day."""
    day = pd.Timestamp(config.CRASH_DATE)
    return pd.DataFrame(
        [
            {
                "model": name,
                "return": float(returns.loc[day]),
                "forecast_volatility": float(fit.volatility.loc[day]),
                "z": float(fit.standardized.loc[day]),
            }
            for name, fit in fits.items()
        ]
    )


def run(returns: pd.Series, n_samples: int = config.NULL_SAMPLES) -> dict[str, pd.DataFrame]:
    """Fit both filters, standardize ex ante and evaluate the annual lepto ratios."""
    fits = fit_models(returns)
    standardized = {name: fit.standardized for name, fit in fits.items()}
    return {
        "estimates": estimate_table(fits),
        "crash_day": crash_day_table(returns, fits),
        "table3": filter_table(returns, standardized, n_samples),
    }


# Section 7: the ratio falls in 73-74% of years under the GARCH filters.
FALLING_SHARE_PAPER = {"GARCH-normal": "0.73", "GJR-t": "0.74"}


def comparison_rows(result: dict[str, pd.DataFrame]) -> list[dict[str, object]]:
    """Every estimate, crash-day value and Table 3 entry next to its replication."""
    estimates = result["estimates"].set_index("model")
    crash = result["crash_day"].set_index("model")
    rows = [
        comparison_row(f"{model}: {name}", printed, estimates.loc[model, name])
        for model, targets in ESTIMATES_PAPER.items()
        for name, printed in targets.items()
    ]
    rows.append(comparison_row("19 Oct 1987: return", CRASH_RETURN_PAPER, crash.loc["GJR-t", "return"]))
    for model, (volatility, z) in CRASH_PAPER.items():
        rows.append(comparison_row(f"19 Oct 1987 {model}: forecast volatility", volatility, crash.loc[model, "forecast_volatility"]))
        rows.append(comparison_row(f"19 Oct 1987 {model}: z", z, crash.loc[model, "z"]))
    paper = {name: TABLE3_PAPER[name] for name in SERIES}
    table3 = result["table3"].set_index("series")
    rows += [
        comparison_row(f"{name}: share of years where the ratio falls", share, table3.loc[name, "share_of_years_falling"])
        for name, share in FALLING_SHARE_PAPER.items()
    ]
    return rows + table_comparisons(result["table3"], "series", paper, "Table 3")


def main() -> None:
    """Run the experiment on the full sample and save its aggregates."""
    result = run(load_market_excess_returns())
    for name, table in result.items():
        save_table(table, f"exp4_{name}")
    save_comparison(comparison_rows(result), "exp4")


if __name__ == "__main__":
    main()
