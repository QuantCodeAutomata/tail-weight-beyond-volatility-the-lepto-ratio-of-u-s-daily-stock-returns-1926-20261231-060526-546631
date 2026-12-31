"""Simulated sampling distributions of the lepto ratio (Sections 4 and 7)."""

from collections.abc import Iterable

import numpy as np

from data.generate_synthetic import draw_samples
from src import config
from src.lepto import lepto_batch


def simulate_lepto(
    distribution: str,
    length: int,
    n_samples: int,
    rng: np.random.Generator,
    df: float | None = None,
    keys: Iterable[str] = ("lr2",),
) -> dict[str, np.ndarray]:
    """Statistics of ``n_samples`` iid samples of ``length`` draws, simulated in chunks.

    ``keys`` selects entries of :func:`src.lepto.lepto_batch`.
    """
    if length < 2 or n_samples < 1:
        raise ValueError("length must be >= 2 and n_samples >= 1")
    keys = tuple(keys)
    per_chunk = max(1, config.SIMULATION_CHUNK_DRAWS // length)
    results = {key: np.empty(n_samples) for key in keys}
    for start in range(0, n_samples, per_chunk):
        size = min(per_chunk, n_samples - start)
        batch = lepto_batch(draw_samples(distribution, (size, length), rng, df))
        for key in keys:
            results[key][start:start + size] = batch[key]
    return results


def null_distributions(
    lengths: Iterable[int],
    n_samples: int = config.NULL_SAMPLES,
    distribution: str = "normal",
    df: float | None = None,
    seed: int = config.SEED,
) -> dict[int, np.ndarray]:
    """Sorted null lepto ratios for every distinct sample length (Section 7).

    The stream of each length is seeded by ``(seed, length)``, so years and return
    series of equal length are tested against the same simulated null.
    """
    return {
        length: np.sort(
            simulate_lepto(distribution, length, n_samples, np.random.default_rng([seed, length]), df)["lr2"]
        )
        for length in sorted({int(n) for n in lengths})
    }


def population_lepto(
    distribution: str, draws: int, rng: np.random.Generator, df: float | None = None
) -> dict[str, float]:
    """Lepto statistics of one very large sample as the population value (Section 3)."""
    batch = lepto_batch(draw_samples(distribution, (1, draws), rng, df))
    return {key: float(value[0]) for key, value in batch.items()}
