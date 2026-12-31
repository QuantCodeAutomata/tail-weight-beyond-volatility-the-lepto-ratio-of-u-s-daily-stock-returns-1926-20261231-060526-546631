"""1-bit lepto-regression: the optimal sorted split of a sample on itself (Section 3).

Custom implementation (paper Eq. 1-2), vectorized over many samples of equal length;
scikit-learn's depth-one regression tree solves the same problem one sample at a time
and is used as a cross-check in the tests.
"""

import numpy as np
from scipy import stats


def lepto_batch(samples: np.ndarray) -> dict[str, np.ndarray]:
    """Lepto-regression and Geary statistics of each row of a 2-D array.

    Parameters
    ----------
    samples: array of shape (m, n) holding m samples of n >= 2 finite observations.

    Returns
    -------
    Dict of length-m arrays: ``lr2`` (lepto ratio), ``lambda2`` (lepto-variance),
    ``mu2`` (macro-variance), ``sigma2`` (total variance, 1/n), ``p_star`` (left
    share), ``break_point``, ``left_mean``, ``right_mean`` (child means), ``mean``, ``mad`` (mean absolute deviation around the
    mean, 1/n), ``geary`` (MAD/sigma) and ``p0`` (share at or below the mean).
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] < 2:
        raise ValueError("samples must be 2-D with at least two observations per row")
    if not np.isfinite(samples).all():
        raise ValueError("samples contain NaN or infinite values")
    n = samples.shape[1]
    ordered = np.sort(samples, axis=1)
    mean = ordered.mean(axis=1)
    centered = ordered - mean[:, None]
    sigma2 = np.mean(centered**2, axis=1)
    if not (sigma2 > 0).all():
        raise ValueError("a sample has zero variance")

    k = np.arange(1, n, dtype=float)
    prefix = np.cumsum(centered, axis=1)
    left_mean = prefix[:, :-1] / k
    right_mean = (prefix[:, -1:] - prefix[:, :-1]) / (n - k)
    share = k / n
    between = share * (1.0 - share) * (right_mean - left_mean) ** 2  # Eq. (1)

    rows = np.arange(samples.shape[0])
    best = np.argmax(between, axis=1)
    mu2 = between[rows, best]
    lambda2 = sigma2 - mu2  # Eq. (2)
    mad = np.mean(np.abs(centered), axis=1)
    return {
        "lr2": lambda2 / sigma2,
        "lambda2": lambda2,
        "mu2": mu2,
        "sigma2": sigma2,
        "p_star": share[best],
        "break_point": 0.5 * (ordered[rows, best] + ordered[rows, best + 1]),
        "left_mean": mean + left_mean[rows, best],
        "right_mean": mean + right_mean[rows, best],
        "mean": mean,
        "mad": mad,
        "geary": mad / np.sqrt(sigma2),
        "p0": np.mean(centered <= 0.0, axis=1),
    }


def lepto_regression(sample: np.ndarray) -> dict[str, float]:
    """Lepto-regression of one sample; same keys as :func:`lepto_batch`."""
    sample = np.asarray(sample, dtype=float)
    if sample.ndim != 1:
        raise ValueError("sample must be 1-D")
    return {key: float(value[0]) for key, value in lepto_batch(sample[None, :]).items()}


def split_between_variance(sample: np.ndarray) -> np.ndarray:
    """B(k), k = 1..n-1, of every sorted split of one sample (Eq. 1)."""
    ordered = np.sort(np.asarray(sample, dtype=float))
    n = ordered.size
    k = np.arange(1, n)
    prefix = np.cumsum(ordered)
    left_mean = prefix[:-1] / k
    right_mean = (prefix[-1] - prefix[:-1]) / (n - k)
    return (k / n) * (1 - k / n) * (right_mean - left_mean) ** 2


def geary_bounds(geary: np.ndarray, p0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Both upper bounds of Lemma 2 (Eq. 4): ``1 - G^2/(4 p0 (1-p0))`` and ``1 - G^2``."""
    geary, p0 = np.asarray(geary, dtype=float), np.asarray(p0, dtype=float)
    return 1.0 - geary**2 / (4.0 * p0 * (1.0 - p0)), 1.0 - geary**2


def mean_split_variance(sample: np.ndarray) -> float:
    """Between-child variance B_0 of the split of one sample at its mean (Lemma 2)."""
    sample = np.asarray(sample, dtype=float)
    below = sample <= sample.mean()
    share = below.mean()
    if not 0.0 < share < 1.0:
        raise ValueError("the split at the mean leaves a child empty")
    return float(share * (1.0 - share) * (sample[~below].mean() - sample[below].mean()) ** 2)


def gaussian_between_variance(z: np.ndarray) -> np.ndarray:
    """B(z) = phi(z)^2 / (Phi(z) (1 - Phi(z))) of a standard normal split at z (Appendix A)."""
    z = np.asarray(z, dtype=float)
    return stats.norm.pdf(z) ** 2 / (stats.norm.cdf(z) * stats.norm.sf(z))
