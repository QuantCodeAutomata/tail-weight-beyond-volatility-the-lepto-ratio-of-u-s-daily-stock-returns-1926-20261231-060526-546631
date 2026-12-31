"""Annual 1-bit lepto-regression of U.S. daily market excess returns, fiscal years 1926-2025.

Reproduces Table 1 and the pooled 1926-2026 lepto ratio (Section 5).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.tree import DecisionTreeRegressor

from data.data_loader import load_market_excess_returns
from src.annual import annual_statistics, split_by_fiscal_year, summary_table
from src.lepto import lepto_regression
from src.report import comparison_row, save_comparison, save_figure, save_table

# Table 1: statistic -> (mean, median, min, min year, max, max year).
TABLE1_PAPER = {
    "lr2": ("0.451", "0.443", "0.324", "1976", "0.637", "1939"),
    "sigma2": ("1.130", "0.605", "0.172", "1964", "7.876", "2008"),
    "excess_kurtosis": ("3.66", "2.03", "-0.50", "1976", "35.6", "1987"),
    "mad": ("0.685", "0.574", "0.295", "1964", "2.055", "1932"),
    "p_star": ("0.407", "0.417", "0.028", "1987", "0.730", "1984"),
}
COLUMNS = ("mean", "median", "min", "min_year", "max", "max_year")


def tree_split_share(values: np.ndarray) -> float:
    """Left-child share of scikit-learn's depth-one regression tree of a sample on itself."""
    features = values.reshape(-1, 1)
    tree = DecisionTreeRegressor(max_depth=1).fit(features, values)
    return float(np.mean(values <= tree.tree_.threshold[0]))


def table1_comparison(summary: pd.DataFrame) -> list[dict[str, object]]:
    """Compare every cell of Table 1 with the replicated summary."""
    rows = []
    labels = dict(zip(TABLE1_PAPER, summary["statistic"], strict=True))
    for column, printed in TABLE1_PAPER.items():
        replicated = summary.set_index("statistic").loc[labels[column]]
        for name, value in zip(COLUMNS, printed, strict=True):
            kind = "exact" if name.endswith("year") else "value"
            rows.append(comparison_row(f"Table 1 {labels[column]}: {name}", value, replicated[name], kind))
    return rows


def moment_convention(returns: pd.Series) -> pd.DataFrame:
    """Summary of annual excess kurtosis with and without the small-sample correction."""
    years = split_by_fiscal_year(returns).values()
    rows = []
    for label, bias in (("bias-corrected", False), ("1/n moment ratios", True)):
        kurtosis = pd.Series([stats.kurtosis(values, bias=bias) for values in years])
        rows.append(
            {
                "estimator": label,
                "mean": kurtosis.mean(),
                "median": kurtosis.median(),
                "min": kurtosis.min(),
                "max": kurtosis.max(),
            }
        )
    return pd.DataFrame(rows)


def run(returns: pd.Series) -> dict[str, object]:
    """Annual statistics, Table 1, pooled lepto ratio and sample checks."""
    annual = annual_statistics(returns)
    pooled = lepto_regression(returns.to_numpy())
    agreement = [
        np.isclose(tree_split_share(values), annual.loc[year, "p_star"])
        for year, values in split_by_fiscal_year(returns).items()
    ]
    sample = {
        "first_date": str(returns.index[0].date()),
        "last_date": str(returns.index[-1].date()),
        "trading_days": len(returns),
        "fiscal_years": len(annual),
        "min_days_per_year": int(annual["n_days"].min()),
        "median_days_per_year": float(annual["n_days"].median()),
        "max_days_per_year": int(annual["n_days"].max()),
        "pooled_lr2": pooled["lr2"],
        "pooled_break_point": pooled["break_point"],
        "pooled_p_star": pooled["p_star"],
        "years_matching_sklearn_tree": int(np.sum(agreement)),
    }
    return {
        "annual": annual,
        "summary": summary_table(annual),
        "sample": sample,
        "moment_convention": moment_convention(returns),
    }


def plot_annual_ratio(annual: pd.DataFrame) -> None:
    """Annual lepto ratio by fiscal year against the Gaussian level."""
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.plot(annual.index, annual["lr2"], marker="o", markersize=3, label="annual lepto ratio")
    axis.axhline(1 - 2 / np.pi, color="black", linestyle="--", label="Gaussian 1 - 2/pi")
    axis.set_xlabel("Fiscal year (starting year)")
    axis.set_ylabel("Lepto ratio")
    axis.set_title("1-bit lepto ratio of daily U.S. market excess returns")
    axis.legend()
    save_figure(figure, "exp1_annual_lepto_ratio")


def main() -> None:
    """Run the experiment on the full sample and save its aggregates."""
    result = run(load_market_excess_returns())
    sample, summary = result["sample"], result["summary"]
    rows = table1_comparison(summary)
    rows += [
        comparison_row("Pooled lepto ratio", "0.578", sample["pooled_lr2"]),
        comparison_row("Trading days", "26274", sample["trading_days"], "exact"),
        comparison_row("Fiscal years", "100", sample["fiscal_years"], "exact"),
        comparison_row("Minimum days per year", "228", sample["min_days_per_year"], "exact"),
        comparison_row("Median days per year", "253", sample["median_days_per_year"], "exact"),
        comparison_row("Maximum days per year", "302", sample["max_days_per_year"], "exact"),
    ]
    save_table(summary, "exp1_table1")
    save_table(pd.DataFrame([sample]), "exp1_sample")
    save_table(result["moment_convention"], "exp1_moment_convention")
    plot_annual_ratio(result["annual"])
    print(sample)
    save_comparison(rows, "exp1")


if __name__ == "__main__":
    main()
