"""Pseudorandom samples for the Monte Carlo experiments (Sections 3, 4 and 7)."""

import numpy as np

DISTRIBUTIONS = ("normal", "uniform", "student_t", "laplace")


def draw_samples(
    distribution: str,
    shape: int | tuple[int, ...],
    rng: np.random.Generator,
    df: float | None = None,
) -> np.ndarray:
    """Draw iid samples; Student-t and Laplace are scaled to unit variance.

    Parameters
    ----------
    distribution: one of ``DISTRIBUTIONS``; ``uniform`` is Uniform(0, 1).
    shape: output shape.
    rng: numpy random generator.
    df: degrees of freedom (> 2), required for ``student_t`` only.
    """
    if distribution == "normal":
        return rng.standard_normal(shape)
    if distribution == "uniform":
        return rng.random(shape)
    if distribution == "laplace":
        return rng.laplace(0.0, 1.0 / np.sqrt(2.0), shape)
    if distribution == "student_t":
        if df is None or df <= 2:
            raise ValueError("student_t needs df > 2 for unit variance")
        return rng.standard_t(df, shape) * np.sqrt((df - 2.0) / df)
    raise ValueError(f"Unknown distribution: {distribution}")
