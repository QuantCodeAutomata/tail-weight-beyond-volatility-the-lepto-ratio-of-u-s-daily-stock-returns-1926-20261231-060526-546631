"""Tests of annual lepto ratios against simulated nulls (Section 7, Eq. 11)."""

import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.annual import annual_lepto_ratios, split_by_fiscal_year
from src.simulation import null_distributions


def upper_tail_p(observed: float, null_sorted: np.ndarray) -> float:
    """Share of simulated ratios at least as large as the observed one."""
    return float(null_sorted.size - np.searchsorted(null_sorted, observed, side="left")) / null_sorted.size


def two_sided_p(observed: float, null_sorted: np.ndarray) -> float:
    """Twice the smaller tail share, capped at one (Section 7)."""
    upper = upper_tail_p(observed, null_sorted)
    lower = float(np.searchsorted(null_sorted, observed, side="right")) / null_sorted.size
    return min(1.0, 2.0 * min(upper, lower))


def null_moments(lengths: pd.Series, nulls: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Null mean m_y and standard deviation s_y of every year."""
    means = np.array([nulls[int(n)].mean() for n in lengths])
    stds = np.array([nulls[int(n)].std(ddof=1) for n in lengths])
    return means, stds


def pooled_z(ratios: pd.Series, lengths: pd.Series, nulls: dict[int, np.ndarray]) -> float:
    """Eq. (11): z of the average annual ratio against the average null."""
    means, stds = null_moments(lengths, nulls)
    return float((ratios.mean() - means.mean()) / (np.sqrt(np.sum(stds**2)) / len(stds)))


def null_test_summary(
    ratios: pd.Series,
    lengths: pd.Series,
    nulls: dict[int, np.ndarray],
    levels: tuple[float, ...],
) -> dict[str, float]:
    """Mean ratio, excess over the null, one-sided rejection counts and pooled z.

    ``binomial_p_*`` is P(count >= observed) under Bin(number of years, level).
    """
    means, _ = null_moments(lengths, nulls)
    p_values = np.array([upper_tail_p(r, nulls[int(n)]) for r, n in zip(ratios, lengths, strict=True)])
    summary = {
        "mean_lr2": float(ratios.mean()),
        "null_mean": float(means.mean()),
        "excess": float(ratios.mean() - means.mean()),
        "pooled_z": pooled_z(ratios, lengths, nulls),
    }
    for level in levels:
        tag = f"{round(level * 100)}pct"
        count = int(np.sum(p_values < level))
        summary[f"reject_{tag}"] = count
        summary[f"binomial_p_{tag}"] = float(stats.binom.sf(count - 1, len(ratios), level))
    return summary


def paired_tests(raw: pd.Series, standardized: pd.Series) -> dict[str, float]:
    """Paired t, Wilcoxon signed-rank and share of years in which the ratio falls."""
    if not raw.index.equals(standardized.index):
        raise ValueError("raw and standardized ratios must cover the same years")
    difference = (raw - standardized).to_numpy()
    t_statistic = difference.mean() / (difference.std(ddof=1) / np.sqrt(difference.size))
    return {
        "paired_t": float(t_statistic),
        "wilcoxon_p": float(stats.wilcoxon(difference).pvalue),
        "share_of_years_falling": float(np.mean(difference > 0)),
    }


def two_sided_classification(
    ratios: pd.Series, lengths: pd.Series, nulls: dict[int, np.ndarray], level: float
) -> pd.Series:
    """Per year: 1 rejected as too fat, -1 rejected as too thin, 0 not rejected."""
    flags = []
    for ratio, n in zip(ratios, lengths, strict=True):
        null = nulls[int(n)]
        rejected = two_sided_p(ratio, null) < level
        flags.append(int(np.sign(ratio - null.mean())) if rejected else 0)
    return pd.Series(flags, index=ratios.index, name="flag")


def two_sided_summary(
    ratios: pd.Series, lengths: pd.Series, nulls: dict[int, np.ndarray], level: float
) -> dict[str, float]:
    """Rejection counts of the model's own null, its mean and the pooled z."""
    flags = two_sided_classification(ratios, lengths, nulls, level)
    total = int((flags != 0).sum())
    means, _ = null_moments(lengths, nulls)
    return {
        "rejections": total,
        "too_fat": int((flags == 1).sum()),
        "too_thin": int((flags == -1).sum()),
        "binomial_p": float(stats.binom.sf(total - 1, len(ratios), level)),
        "mean_lr2": float(ratios.mean()),
        "null_mean": float(means.mean()),
        "pooled_z": pooled_z(ratios, lengths, nulls),
    }


def year_lengths(series: pd.Series) -> pd.Series:
    """Number of observations of each fiscal year of a date-indexed series."""
    return pd.Series(
        {year: len(values) for year, values in split_by_fiscal_year(series).items()}, name="n_days"
    ).rename_axis("fiscal_year")


def filter_table(
    returns: pd.Series,
    filtered: dict[str, pd.Series],
    n_samples: int = config.NULL_SAMPLES,
) -> pd.DataFrame:
    """Rows of Table 3: the raw returns and each standardized series against Gaussian nulls.

    Parameters
    ----------
    returns: daily returns in percent.
    filtered: filter name -> standardized returns, which may start later than ``returns``.
    n_samples: simulated null samples per year length.

    Returns
    -------
    One row per series with the keys of :func:`null_test_summary`, ``share_removed``
    (1 - excess / raw excess) and, for filters, the paired tests against raw.
    """
    series = {"raw": returns, **filtered}
    lengths = {name: year_lengths(values) for name, values in series.items()}
    nulls = null_distributions(pd.concat(lengths.values()).unique(), n_samples)
    raw_ratios = annual_lepto_ratios(returns)
    rows = []
    for name, values in series.items():
        ratios = annual_lepto_ratios(values)
        row = {"series": name, **null_test_summary(ratios, lengths[name], nulls, config.REJECTION_LEVELS)}
        if name != "raw":
            row.update(paired_tests(raw_ratios, ratios))
        rows.append(row)
    table = pd.DataFrame(rows)
    table["share_removed"] = 1.0 - table["excess"] / table.loc[0, "excess"]
    return table
