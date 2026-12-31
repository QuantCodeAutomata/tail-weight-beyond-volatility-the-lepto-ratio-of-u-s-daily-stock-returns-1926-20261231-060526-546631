"""What explains the annual lepto ratio: tail weight, the Geary bound, scale invariance, and split geometry.

Reproduces Table 2, Eq. (6), the scale-invariance and Geary-bound regressions, the
split-geometry and single-day results of Sections 4.3 and 6, and Figures 1 and 2.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter
from scipy import stats

from data.data_loader import load_market_excess_returns
from src import config
from src.annual import annual_statistics
from src.determinants import (
    GAUSSIAN_LEPTO,
    crash_sensitivity,
    geary_regression,
    kurtosis_specification,
    lopsided_years,
    probe_sensitivity,
    scale_invariance,
    split_geometry,
    student_t_mapping,
    univariate_table,
)
from src.report import comparison_row, save_comparison, save_figure, save_table

# Table 2: variable -> (Pearson r, Spearman rho, R^2); None where the table is blank.
TABLE2_PAPER = {
    "1 - G^2": ("0.96", None, "0.93"),
    "ln K": ("0.90", "0.89", "0.81"),
    "excess kurtosis": ("0.79", "0.89", "0.63"),
    "split balance 4p*(1-p*)": ("-0.61", "-0.47", "0.37"),
    "absolute skewness": ("0.52", "0.46", "0.27"),
    "left share p*": ("-0.50", "-0.40", "0.25"),
    "break point": ("-0.50", "-0.34", "0.25"),
    "skewness": ("-0.38", "-0.36", "0.14"),
    "ln sigma^2": ("0.21", "0.13", "0.04"),
    "calendar year": ("-0.17", "-0.18", "0.03"),
}
# Section 6 numbers by analysis: key -> (paper value, comparison kind).
SECTION6_PAPER = {
    "kurtosis_specification": {
        "intercept": ("0.281", "value"),
        "slope": ("0.0986", "value"),
        "r2": ("0.81", "value"),
        "doubling_effect": ("0.07", "value"),
        "augmented_r2": ("0.83", "value"),
        "max_abs_t_added": ("1.6", "at_most"),
    },
    "scale_invariance": {
        "correlation": ("0.990", "value"),
        "origin_slope": ("0.472", "value"),
        "origin_r2": ("0.987", "value"),
        "log_slope": ("1.029", "value"),
        "log_slope_se_hc1": ("0.0145", "value"),
        "unit_t_hc1": ("2.00", "value"),
        "unit_p_hc1": ("0.048", "value"),
        "unit_p_hc3": ("0.054", "value"),
    },
    "geary_regression": {
        "correlation": ("0.963", "value"),
        "slope": ("0.813", "value"),
        "slope_se_hc1": ("0.040", "value"),
        "r2": ("0.93", "value"),
        "joint_t_bound": ("9.6", "value"),
        "joint_t_ln_k": ("2.5", "value"),
        "max_overshoot": ("0.0004", "at_most"),
        "gap_balance_correlation": ("-0.87", "value"),
    },
    "split_geometry": {
        "break_mean_correlation": ("0.24", "value"),
        "years_break_below_mean": ("72", "value"),
        "binomial_z": ("4.4", "value"),
        "binomial_p": ("0.0001", "at_most"),
        "median_standardized_break": ("-0.13", "value"),
        "spearman_break_p_star": ("0.998", "value"),
        "probe_median_standardized_break": ("-0.9", "value"),
        "probe_normal_quantile": ("-1.28", "value"),
        "lowest_p_star": ("0.028", "value"),
        "lowest_p_star_standardized_break": ("-1.86", "value"),
    },
    "crash_sensitivity": {
        "lr2_fall": ("0.05", "value"),
        "geary_bound_fall": ("0.15", "value"),
        "excess_kurtosis_fall": ("0.73", "value"),
    },
    "student_t_mapping": {
        "correlation": ("0.885", "value"),
        "mae": ("0.031", "value"),
    },
}
# Lopsided years of Section 6: fiscal year -> (gap below the bound, left share p*).
LOPSIDED_PAPER = {
    1929: ("0.10", "0.127"),
    1987: ("0.09", "0.028"),
    2019: ("0.09", "0.126"),
    1948: ("0.06", "0.187"),
    2017: ("0.06", "0.104"),
}


# Section 6: the four fiscal years with the lowest ratios, within noise of the Gaussian level.
LOWEST_YEARS_PAPER = (1976, 1975, 2004, 1968)


def run(returns: pd.Series, mapping_draws: int = config.T_MAPPING_DRAWS) -> dict[str, object]:
    """All cross-year analyses of the annual lepto ratio."""
    annual = annual_statistics(returns)
    return {
        "annual": annual,
        "table2": univariate_table(annual),
        "kurtosis_specification": kurtosis_specification(annual),
        "scale_invariance": scale_invariance(annual),
        "geary_regression": geary_regression(annual),
        "split_geometry": split_geometry(annual),
        "crash_sensitivity": crash_sensitivity(returns),
        "student_t_mapping": student_t_mapping(annual, mapping_draws),
    }


def comparison_rows(result: dict[str, object], lopsided: pd.DataFrame) -> list[dict[str, object]]:
    """Every Section 6 number next to its replication."""
    table2 = result["table2"].set_index("variable")
    rows = []
    for variable, printed in TABLE2_PAPER.items():
        for column, value in zip(("pearson_r", "spearman_rho", "r2"), printed, strict=True):
            if value is not None:
                rows.append(comparison_row(f"Table 2 {variable}: {column}", value, table2.loc[variable, column]))
    for analysis, targets in SECTION6_PAPER.items():
        for key, (value, kind) in targets.items():
            rows.append(comparison_row(f"{analysis}: {key}", value, result[analysis][key], kind))
    by_year = lopsided.set_index("year")
    for year, (gap, p_star) in LOPSIDED_PAPER.items():
        rows.append(comparison_row(f"fiscal {year}: gap below bound", gap, by_year.loc[year, "gap"]))
        rows.append(comparison_row(f"fiscal {year}: p*", p_star, by_year.loc[year, "p_star"]))
    lowest = set(result["annual"]["lr2"].nsmallest(len(LOWEST_YEARS_PAPER)).index)
    named = len(lowest & set(LOWEST_YEARS_PAPER))
    rows.append(comparison_row("named years among the four lowest ratios", "4", named, "exact"))
    return rows


def plot_tail_and_scale(annual: pd.DataFrame, result: dict[str, object]) -> None:
    """Figure 1: lepto ratio against excess kurtosis, lepto-variance against total variance."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    fit, scale = result["kurtosis_specification"], result["scale_invariance"]
    left.scatter(annual["excess_kurtosis"], annual["lr2"], s=14, label="fiscal years")
    grid = np.linspace(annual["excess_kurtosis"].min(), annual["excess_kurtosis"].max(), 400)
    left.plot(grid, fit["intercept"] + fit["slope"] * np.log(grid + 3.0), color="black", label="a + b ln K")
    left.axhline(GAUSSIAN_LEPTO, color="grey", linestyle="--", label="Gaussian 1 - 2/pi")
    left.set_xscale("symlog", linthresh=1.0)
    left.set_xlabel("Excess kurtosis")
    left.set_ylabel("Lepto ratio")
    left.set_title("Tail weight")
    left.legend()
    right.scatter(annual["sigma2"], annual["lambda2"], s=14, label="fiscal years")
    line = np.array([annual["sigma2"].min(), annual["sigma2"].max()])
    right.plot(line, scale["origin_slope"] * line, color="black", label=f"{scale['origin_slope']:.3f} x")
    right.set_xscale("log")
    right.set_yscale("log")
    right.xaxis.set_minor_formatter(NullFormatter())
    right.set_xlabel("Total energy (%^2)")
    right.set_ylabel("Lepto-variance (%^2)")
    right.set_title("Scale invariance")
    right.legend()
    save_figure(figure, "exp3_figure1_tail_and_scale")


def plot_bound_and_geometry(annual: pd.DataFrame) -> None:
    """Figure 2: lepto ratio against the Geary bound, standardized break point against p*."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    left.scatter(annual["geary_bound"], annual["lr2"], s=14, label="fiscal years")
    line = np.array([annual["geary_bound"].min(), annual["geary_bound"].max()])
    left.plot(line, line, color="black", label="45 degree line (bound)")
    left.set_xlabel("1 - (MAD / sigma)^2")
    left.set_ylabel("Lepto ratio")
    left.set_title("Geary bound")
    left.legend()
    standardized = (annual["break_point"] - annual["mean"]) / np.sqrt(annual["sigma2"])
    right.scatter(annual["p_star"], standardized, s=14, label="fiscal years")
    grid = np.linspace(annual["p_star"].min(), annual["p_star"].max(), 300)
    right.plot(grid, stats.norm.ppf(grid), color="black", label="Phi^-1(p)")
    right.axhline(0.0, color="grey", linewidth=0.8)
    right.set_xlabel("Left share p*")
    right.set_ylabel("(break point - mean) / sigma")
    right.set_title("Split geometry")
    right.legend()
    save_figure(figure, "exp3_figure2_bound_and_geometry")


def main() -> None:
    """Run the experiment on the full sample and save its aggregates."""
    result = run(load_market_excess_returns())
    lopsided = lopsided_years(result["annual"])
    save_table(result["table2"], "exp3_table2")
    save_table(probe_sensitivity(result["annual"]), "exp3_probe_sensitivity")
    for analysis in SECTION6_PAPER:
        save_table(pd.DataFrame([result[analysis]]), f"exp3_{analysis}")
    plot_tail_and_scale(result["annual"], result)
    plot_bound_and_geometry(result["annual"])
    save_comparison(comparison_rows(result, lopsided), "exp3")


if __name__ == "__main__":
    main()
