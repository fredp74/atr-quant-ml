"""Regression tests for joint bootstrap simulation."""

import numpy as np
import pytest

from atr_quant_ml.regimes.bootstrap import (
    RegimeBootstrapEngine,
)

from atr_quant_ml.regimes.simulation import (
    simulate_regime_bootstrap,
)

from atr_quant_ml.risk.bootstrap import (
    bootstrap_indices,
)


@pytest.fixture
def engine():

    rng = np.random.default_rng(42)

    returns = rng.normal(
        0.0002,
        0.01,
        size=(120, 3),
    )

    masks = np.column_stack([
        np.arange(120) < 60,
        np.arange(120) >= 60,
    ])

    return RegimeBootstrapEngine(
        returns,
        masks,
    )


@pytest.mark.parametrize("method", [
    "moving",
    "stationary",
])
@pytest.mark.parametrize("block_size", [5, 21, 63])
def test_generator_integration(
    engine,
    method,
    block_size,
):

    result = simulate_regime_bootstrap(
        engine,
        method=method,
        block_size=block_size,
        replications=17,
        batch_size=7,
        seed=42,
    )

    assert result.samples.shape == (17, 2, 2, 3)
    assert result.regime_counts.shape == (17, 2)

    rng = np.random.default_rng(42)

    indices = np.stack([
        bootstrap_indices(
            n=120,
            block_size=block_size,
            rng=rng,
            method=method,
        )
        for _ in range(17)
    ])

    expected = engine.evaluate_indices(indices)

    np.testing.assert_allclose(
        result.samples,
        expected.deltas,
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )

    np.testing.assert_array_equal(
        result.regime_counts,
        expected.observations,
    )

    np.testing.assert_array_equal(
        result.regime_counts.sum(axis=1),
        np.full(17, 120),
    )


@pytest.mark.parametrize("method", [
    "moving",
    "stationary",
])
def test_batch_reproducibility(engine, method):

    first = simulate_regime_bootstrap(
        engine,
        method=method,
        block_size=21,
        replications=19,
        batch_size=1,
    )

    second = simulate_regime_bootstrap(
        engine,
        method=method,
        block_size=21,
        replications=19,
        batch_size=8,
    )

    np.testing.assert_allclose(
        first.samples,
        second.samples,
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )

    np.testing.assert_array_equal(
        first.regime_counts,
        second.regime_counts,
    )


def test_seed_reproducibility(engine):

    first = simulate_regime_bootstrap(
        engine,
        replications=20,
        seed=42,
    )

    second = simulate_regime_bootstrap(
        engine,
        replications=20,
        seed=42,
    )

    np.testing.assert_allclose(
        first.samples,
        second.samples,
        equal_nan=True,
    )


def test_different_seeds(engine):

    first = simulate_regime_bootstrap(
        engine,
        replications=20,
        seed=42,
    )

    second = simulate_regime_bootstrap(
        engine,
        replications=20,
        seed=43,
    )

    assert not np.allclose(
        first.samples,
        second.samples,
        equal_nan=True,
    )


@pytest.mark.parametrize("kwargs", [
    {"method": "invalid"},
    {"block_size": 0},
    {"block_size": 121},
    {"block_size": True},
    {"replications": 1},
    {"replications": 2.5},
    {"batch_size": 0},
    {"seed": -1},
])
def test_invalid_configuration(engine, kwargs):

    settings = {
        "replications": 10,
        "block_size": 21,
    }

    settings.update(kwargs)

    with pytest.raises(ValueError):
        simulate_regime_bootstrap(
            engine,
            **settings,
        )


def test_observed_preserved(engine):

    result = simulate_regime_bootstrap(
        engine,
        replications=10,
    )

    expected = engine.observed()

    np.testing.assert_allclose(
        result.observed,
        expected.deltas[0],
        equal_nan=True,
    )

    np.testing.assert_array_equal(
        result.observed_counts,
        expected.observations[0],
    )
