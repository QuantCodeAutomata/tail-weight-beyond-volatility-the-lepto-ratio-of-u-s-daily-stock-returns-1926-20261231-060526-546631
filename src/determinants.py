"""Cross-year determinants of the annual lepto ratio (Sections 4.3 and 6).

Every function takes the annual table of :func:`src.annual.annual_statistics`
(one row per fiscal year, indexed by the starting year).
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src import config
from src.annual import fiscal_year, year_statistics
from src.simulation import population_lepto

GAUSSIAN_LEPTO = 1.0 - 2.0 / np.pi


def _robust_ols(y: pd.Series, x: pd.DataFrame, cov_type: str = "HC1", constant: bool = True):
    """OLS with heteroskedasticity-robust standard errors and t reference distribution."""
    design = sm.add_constant(x) if constant else x
    return sm.OLS(y, design).fit(cov_type=cov_type, use_t=True)


def candidate_variables(annual: pd.DataFrame) -> pd.DataFrame:
    """The explanatory variables of Table 2, in the paper's order."""
    return pd.DataFrame(
        {
            "1 - G^2": annual["geary_bound"],
            "ln K": np.log(annual["kurtosis"]),
            "excess kurtosis": annual["excess_kurtosis"],
            "split balance 4p*(1-p*)": 4.0 * annual["p_star"] * (1.0 - annual["p_star"]),
            "absolute skewness": annual["skew"].abs(),
            "left share p*": annual["p_star"],
            "break point": annual["break_point"],
            "skewness": annual["skew"],
            "ln sigma^2": np.log(annual["sigma2"]),
            "calendar year": pd.Series(annual.index, index=annual.index, dtype=float),
        }
    )


def univariate_table(annual: pd.DataFrame) -> pd.DataFrame:
    """Table 2: Pearson r, Spearman rho, R^2 and HC1 slope tests of the lepto ratio."""
    rows = []
    for name, variable in candidate_variables(annual).items():
        fit = _robust_ols(annual["lr2"], variable.to_frame())
        rows.append(
            {
                "variable": name,
                "pearson_r": float(stats.pearsonr(variable, annual["lr2"]).statistic),
                "spearman_rho": float(stats.spearmanr(variable, annual["lr2"]).statistic),
                "r2": float(fit.rsquared),
                "slope": float(fit.params.iloc[1]),
                "se_hc1": float(fit.bse.iloc[1]),
                "t_hc1": float(fit.tvalues.iloc[1]),
            }
        )
    return pd.DataFrame(rows)


def kurtosis_specification(annual: pd.DataFrame) -> dict[str, float]:
    """Eq. (6), lR^2 = a + b ln K, and the regression augmented by skewness, size and trend."""
    log_kurtosis = np.log(annual["kurtosis"]).rename("ln_k")
    base = _robust_ols(annual["lr2"], log_kurtosis.to_frame())
    augmented = pd.DataFrame(
        {
            "ln_k": log_kurtosis,
            "skew": annual["skew"],
            "ln_sigma2": np.log(annual["sigma2"]),
            "trend": pd.Series(annual.index - annual.index.min(), index=annual.index, dtype=float),
        }
    )
    full = _robust_ols(annual["lr2"], augmented)
    added = full.tvalues[["skew", "ln_sigma2", "trend"]]
    return {
        "intercept": float(base.params["const"]),
        "slope": float(base.params["ln_k"]),
        "r2": float(base.rsquared),
        "doubling_effect": float(base.params["ln_k"] * np.log(2.0)),
        "augmented_r2": float(full.rsquared),
        "t_skew": float(added["skew"]),
        "t_ln_sigma2": float(added["ln_sigma2"]),
        "t_trend": float(added["trend"]),
        "max_abs_t_added": float(added.abs().max()),
    }


def scale_invariance(annual: pd.DataFrame) -> dict[str, float]:
    """Lepto-variance against total variance: levels through the origin and log-log."""
    lambda2, sigma2 = annual["lambda2"], annual["sigma2"]
    origin = sm.OLS(lambda2, sigma2.to_frame()).fit()
    residual = lambda2 - origin.predict(sigma2.to_frame())
    log_y, log_x = np.log(lambda2), np.log(sigma2).to_frame("ln_sigma2")
    result = {
        "correlation": float(np.corrcoef(lambda2, sigma2)[0, 1]),
        "origin_slope": float(origin.params.iloc[0]),
        # Uncentred R^2 of a no-intercept fit; the centred value is reported beside it.
        "origin_r2": float(origin.rsquared),
        "origin_r2_centred": float(1.0 - np.sum(residual**2) / np.sum((lambda2 - lambda2.mean()) ** 2)),
    }
    for cov_type in ("HC1", "HC3"):
        fit = _robust_ols(log_y, log_x, cov_type)
        slope, se = float(fit.params["ln_sigma2"]), float(fit.bse["ln_sigma2"])
        t_unit = (slope - 1.0) / se
        tag = cov_type.lower()
        result["log_slope"] = slope
        result[f"log_slope_se_{tag}"] = se
        result[f"unit_t_{tag}"] = t_unit
        result[f"unit_p_{tag}"] = float(2.0 * stats.t.sf(abs(t_unit), fit.df_resid))
    return result


def geary_regression(annual: pd.DataFrame) -> dict[str, float]:
    """The annual Geary bound 1 - G^2: fit, joint fit with ln K, overshoot and gap."""
    bound, ratio = annual["geary_bound"], annual["lr2"]
    single = _robust_ols(ratio, bound.to_frame("bound"))
    joint = _robust_ols(ratio, pd.DataFrame({"bound": bound, "ln_k": np.log(annual["kurtosis"])}))
    gap = bound - ratio
    balance = 4.0 * annual["p_star"] * (1.0 - annual["p_star"])
    return {
        "correlation": float(np.corrcoef(bound, ratio)[0, 1]),
        "intercept": float(single.params["const"]),
        "slope": float(single.params["bound"]),
        "slope_se_hc1": float(single.bse["bound"]),
        "r2": float(single.rsquared),
        "joint_t_bound": float(joint.tvalues["bound"]),
        "joint_t_ln_k": float(joint.tvalues["ln_k"]),
        "max_overshoot": float(max(0.0, (-gap).max())),
        "years_above_bound": int((gap < 0).sum()),
        "gap_balance_correlation": float(np.corrcoef(gap, balance)[0, 1]),
    }


def lopsided_years(annual: pd.DataFrame, years: tuple[int, ...] = config.LOPSIDED_YEARS) -> pd.DataFrame:
    """Gap below the Geary bound and left share of the years Section 6 quotes."""
    gap = annual["geary_bound"] - annual["lr2"]
    rank = gap.rank(ascending=False).astype(int)
    return pd.DataFrame(
        {
            "year": list(years),
            "gap": [float(gap.loc[year]) for year in years],
            "p_star": [float(annual.loc[year, "p_star"]) for year in years],
            "gap_rank": [int(rank.loc[year]) for year in years],
        }
    )


def split_geometry(annual: pd.DataFrame) -> dict[str, float]:
    """Position of the optimal break point relative to the year mean (Section 6)."""
    standardized = (annual["break_point"] - annual["mean"]) / np.sqrt(annual["sigma2"])
    below = int((annual["break_point"] < annual["mean"]).sum())
    n = len(annual)
    probe = (annual["p_star"] - config.P_STAR_PROBE).abs() <= config.P_STAR_PROBE_HALF_WIDTH
    lowest = annual["p_star"].idxmin()
    return {
        "break_mean_correlation": float(np.corrcoef(annual["break_point"], annual["mean"])[0, 1]),
        "years_break_below_mean": below,
        "binomial_z": float((below - 0.5 * n) / np.sqrt(0.25 * n)),
        "binomial_p": float(stats.binomtest(below, n, 0.5).pvalue),
        "median_standardized_break": float(standardized.median()),
        "spearman_break_p_star": float(stats.spearmanr(standardized, annual["p_star"]).statistic),
        "probe_years": int(probe.sum()),
        "probe_median_standardized_break": float(standardized[probe].median()),
        "probe_normal_quantile": float(stats.norm.ppf(config.P_STAR_PROBE)),
        "lowest_p_star_year": int(lowest),
        "lowest_p_star": float(annual.loc[lowest, "p_star"]),
        "lowest_p_star_standardized_break": float(standardized.loc[lowest]),
    }


def probe_sensitivity(
    annual: pd.DataFrame,
    half_widths: tuple[float, ...] = config.P_STAR_PROBE_SENSITIVITY_HALF_WIDTHS,
) -> pd.DataFrame:
    """Median standardized break point near the probe left share, by neighbourhood half-width."""
    standardized = (annual["break_point"] - annual["mean"]) / np.sqrt(annual["sigma2"])
    rows = []
    for half_width in half_widths:
        probe = (annual["p_star"] - config.P_STAR_PROBE).abs() <= half_width
        rows.append(
            {
                "half_width": half_width,
                "probe_years": int(probe.sum()),
                "median_standardized_break": float(standardized[probe].median()),
            }
        )
    return pd.DataFrame(rows)


def crash_sensitivity(returns: pd.Series, crash_date: str = config.CRASH_DATE) -> dict[str, float]:
    """Relative change of the crash year's tail measures when the crash day is dropped."""
    day = pd.Timestamp(crash_date)
    if day not in returns.index:
        raise ValueError(f"{crash_date} is not in the sample")
    years = fiscal_year(returns.index)
    year = years[returns.index.get_loc(day)]
    in_year = returns[years == year]
    with_day = year_statistics(in_year.to_numpy())
    without_day = year_statistics(in_year.drop(day).to_numpy())
    result: dict[str, float] = {"fiscal_year": int(year), "crash_return": float(returns.loc[day])}
    for key in ("lr2", "geary_bound", "excess_kurtosis"):
        result[f"{key}_with"] = with_day[key]
        result[f"{key}_without"] = without_day[key]
        result[f"{key}_fall"] = 1.0 - without_day[key] / with_day[key]
    return result


def t_degrees_of_freedom(kurtosis: float) -> float:
    """Degrees of freedom of the Student-t with kurtosis K = 3 + 6/(nu - 4); inf if K <= 3."""
    return float(4.0 + 6.0 / (kurtosis - 3.0)) if kurtosis > 3.0 else float("inf")


def student_t_mapping(
    annual: pd.DataFrame, draws: int = config.T_MAPPING_DRAWS, seed: int = config.SEED
) -> dict[str, float]:
    """Predict each year's ratio by the population ratio of the t with the same kurtosis.

    Years with K <= 3 have no finite-kurtosis t counterpart and take the Gaussian value.
    All years share one random stream per seed, so predictions differ only through nu.
    """
    predictions = []
    for kurtosis in annual["kurtosis"]:
        df = t_degrees_of_freedom(float(kurtosis))
        if np.isinf(df):
            predictions.append(GAUSSIAN_LEPTO)
            continue
        rng = np.random.default_rng(seed)
        predictions.append(population_lepto("student_t", draws, rng, df)["lr2"])
    predicted = np.array(predictions)
    error = annual["lr2"].to_numpy() - predicted
    return {
        "correlation": float(np.corrcoef(predicted, annual["lr2"])[0, 1]),
        "mae": float(np.mean(np.abs(error))),
        "mean_error": float(np.mean(error)),
        "years_at_gaussian_value": int((annual["kurtosis"] <= 3.0).sum()),
    }
