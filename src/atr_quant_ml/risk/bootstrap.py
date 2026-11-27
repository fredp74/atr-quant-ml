"""Time-series block bootstrap engine.

AlgoTradingResearch - ATR Quant ML
BUILD 010 - Statistical Robustness
"""

from numbers import Integral

import numpy as np


def _validate_parameters(n, block_size):
    if not isinstance(n, Integral) or n < 2:
        raise ValueError("n must be an integer >= 2")

    if not isinstance(block_size, Integral):
        raise ValueError("block_size must be an integer")

    if not 1 <= block_size <= n:
        raise ValueError("block_size must be between 1 and n")


def moving_block_indices(
    n: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate fixed-length, non-circular block indices."""

    _validate_parameters(n, block_size)

    n_blocks = (n + block_size - 1) // block_size

    starts = rng.integers(
        0,
        n - block_size + 1,
        size=n_blocks,
    )

    offsets = np.arange(block_size)

    indices = (
        starts[:, None] + offsets[None, :]
    ).reshape(-1)

    return indices[:n]


def stationary_bootstrap_indices(
    n: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate circular blocks with geometric lengths."""

    _validate_parameters(n, block_size)

    probability = 1.0 / block_size

    indices = np.empty(n, dtype=np.int64)
    position = 0

    while position < n:
        start = rng.integers(0, n)
        length = int(rng.geometric(probability))
        length = min(length, n - position)

        indices[position:position + length] = (
            start + np.arange(length)
        ) % n

        position += length

    return indices


def bootstrap_indices(
    n: int,
    block_size: int,
    rng: np.random.Generator,
    method: str = "moving",
) -> np.ndarray:
    """Dispatch to the requested bootstrap method."""

    if method == "moving":
        return moving_block_indices(
            n, block_size, rng
        )

    if method == "stationary":
        return stationary_bootstrap_indices(
            n, block_size, rng
        )

    raise ValueError(
        f"Unsupported bootstrap method: {method}"
    )


def paired_bootstrap_sample(
    strategy,
    benchmark,
    block_size: int,
    rng: np.random.Generator,
    method: str = "moving",
):
    """Resample aligned strategy and benchmark returns."""

    strategy = np.asarray(strategy, dtype=float)
    benchmark = np.asarray(benchmark, dtype=float)

    if strategy.ndim != 1 or benchmark.ndim != 1:
        raise ValueError("Returns must be one-dimensional")

    if strategy.shape != benchmark.shape:
        raise ValueError("Return series must have equal length")

    if not np.isfinite(strategy).all():
        raise ValueError("Invalid strategy returns")

    if not np.isfinite(benchmark).all():
        raise ValueError("Invalid benchmark returns")

    if (strategy <= -1).any() or (benchmark <= -1).any():
        raise ValueError("Returns must be greater than -1")

    indices = bootstrap_indices(
        len(strategy),
        block_size,
        rng,
        method,
    )

    return strategy[indices], benchmark[indices]
