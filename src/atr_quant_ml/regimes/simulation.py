"""Joint regime-conditioned bootstrap simulation.

ATR Quant ML - BUILD 012 - EXP005.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from atr_quant_ml.risk.bootstrap import bootstrap_indices

from atr_quant_ml.regimes.bootstrap import (
    BOOTSTRAP_METRICS,
    RegimeBootstrapEngine,
)


@dataclass(frozen=True)
class RegimeBootstrapDistribution:

    observed: np.ndarray
    observed_counts: np.ndarray
    samples: np.ndarray
    regime_counts: np.ndarray

    method: str
    block_size: int
    replications: int
    seed: int
    elapsed_seconds: float


def _validate_integer(value, name, minimum=1):

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"Invalid {name}")


def simulate_regime_bootstrap(
    engine,
    method="stationary",
    block_size=63,
    replications=10000,
    batch_size=128,
    seed=42,
):

    if not isinstance(engine, RegimeBootstrapEngine):
        raise TypeError("Invalid bootstrap engine")

    if method not in ("moving", "stationary"):
        raise ValueError("Unsupported bootstrap method")

    _validate_integer(block_size, "block_size")
    _validate_integer(replications, "replications", 2)
    _validate_integer(batch_size, "batch_size")
    _validate_integer(seed, "seed", 0)

    n = engine.n_observations

    if n < 2 or block_size > n:
        raise ValueError("Invalid bootstrap block size")

    started = perf_counter()

    rng = np.random.default_rng(seed)

    observed = engine.observed()

    samples = np.empty(
        (
            replications,
            engine.n_regimes,
            engine.n_strategies - 1,
            len(BOOTSTRAP_METRICS),
        ),
        dtype=np.float64,
    )

    regime_counts = np.empty(
        (replications, engine.n_regimes),
        dtype=np.int64,
    )

    for start in range(0, replications, batch_size):

        stop = min(
            start + batch_size,
            replications,
        )

        size = stop - start

        indices = np.empty(
            (size, n),
            dtype=np.int64,
        )

        for row in range(size):

            indices[row] = bootstrap_indices(
                n=n,
                block_size=block_size,
                rng=rng,
                method=method,
            )

        result = engine.evaluate_indices(indices)

        samples[start:stop] = result.deltas

        regime_counts[start:stop] = (
            result.observations
        )

    return RegimeBootstrapDistribution(
        observed=observed.deltas[0],
        observed_counts=observed.observations[0],
        samples=samples,
        regime_counts=regime_counts,
        method=method,
        block_size=block_size,
        replications=replications,
        seed=seed,
        elapsed_seconds=perf_counter() - started,
    )
