"""Regression tests for the EXP005 bootstrap engine."""

import numpy as np
import pytest

from atr_quant_ml.regimes.bootstrap import (
    BOOTSTRAP_METRICS,
    RegimeBootstrapEngine,
    indices_to_counts,
)


@pytest.fixture
def dataset():

    rng = np.random.default_rng(42)

    returns = rng.normal(
        0.0003,
        0.01,
        size=(120, 3),
    )

    masks = np.column_stack([
        np.arange(120) < 60,
        np.arange(120) >= 60,
        np.ones(120, dtype=bool),
    ])

    return returns, masks


def direct_statistics(values, active=0):

    benchmarks = [
        i for i in range(values.shape[1])
        if i != active
    ]

    if len(values) == 0:
        return np.full((len(benchmarks), 3), np.nan)

    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=0)

    std[np.all(values == values[0], axis=0)] = 0

    sharpe = np.divide(
        mean * np.sqrt(252),
        std,
        out=np.full_like(mean, np.nan),
        where=std > 0,
    )

    log_mean = np.log1p(values).mean(axis=0)

    return np.stack([
        252 * (mean[active] - mean[benchmarks]),
        sharpe[active] - sharpe[benchmarks],
        log_mean[active] - log_mean[benchmarks],
    ], axis=-1)


def test_metric_order():

    assert BOOTSTRAP_METRICS == (
        "annualized_mean_return_delta",
        "conditional_sharpe_delta",
        "mean_daily_log_return_delta",
    )


def test_indices_to_counts():

    indices = np.array([
        [0, 0, 1, 3],
        [2, 2, 2, 2],
    ])

    expected = np.array([
        [2, 1, 0, 1],
        [0, 0, 4, 0],
    ])

    np.testing.assert_array_equal(
        indices_to_counts(indices, 4),
        expected,
    )


@pytest.mark.parametrize("indices", [
    np.array([0, 1, 2]),
    np.empty((0, 3), dtype=int),
    np.array([[0, 1]]),
    np.array([[0, 1, -1]]),
    np.array([[0, 1, 3]]),
    np.array([[0., 1., 2.]]),
])
def test_invalid_indices(indices):

    with pytest.raises(ValueError):
        indices_to_counts(indices, 3)


@pytest.mark.parametrize("active", [0, 1, 2])
def test_observed_statistics(dataset, active):

    returns, masks = dataset

    engine = RegimeBootstrapEngine(
        returns,
        masks,
        active_index=active,
    )

    result = engine.observed()

    np.testing.assert_array_equal(
        result.observations[0],
        masks.sum(axis=0),
    )

    for regime in range(masks.shape[1]):

        expected = direct_statistics(
            returns[masks[:, regime]],
            active=active,
        )

        np.testing.assert_allclose(
            result.deltas[0, regime],
            expected,
            rtol=1e-10,
            atol=1e-12,
            equal_nan=True,
        )


@pytest.mark.parametrize("seed", [1, 42, 123])
def test_resampled_statistics(dataset, seed):

    returns, masks = dataset

    rng = np.random.default_rng(seed)

    indices = rng.integers(
        0,
        len(returns),
        size=(16, len(returns)),
    )

    engine = RegimeBootstrapEngine(
        returns,
        masks,
    )

    result = engine.evaluate_indices(indices)

    for row, sample in enumerate(indices):

        for regime in range(masks.shape[1]):

            selected = sample[
                masks[sample, regime]
            ]

            assert result.observations[
                row, regime
            ] == len(selected)

            np.testing.assert_allclose(
                result.deltas[row, regime],
                direct_statistics(returns[selected]),
                rtol=1e-10,
                atol=1e-12,
                equal_nan=True,
            )


def test_counts_indices_equivalence(dataset):

    returns, masks = dataset

    rng = np.random.default_rng(42)

    indices = rng.integers(
        0, 120, size=(8, 120)
    )

    engine = RegimeBootstrapEngine(
        returns,
        masks,
    )

    first = engine.evaluate_indices(indices)

    second = engine.evaluate_counts(
        indices_to_counts(indices, 120)
    )

    np.testing.assert_allclose(
        first.deltas,
        second.deltas,
        equal_nan=True,
    )


def test_absent_regime(dataset):

    returns, masks = dataset

    engine = RegimeBootstrapEngine(
        returns,
        masks,
    )

    indices = np.zeros(
        (1, 120),
        dtype=int,
    )

    result = engine.evaluate_indices(indices)

    assert result.observations[0, 1] == 0
    assert np.isnan(result.deltas[0, 1]).all()


@pytest.mark.parametrize("constant", [0., 0.001, -0.001])
def test_constant_return_sharpe(dataset, constant):

    returns, masks = dataset

    returns[:, 0] = constant

    engine = RegimeBootstrapEngine(
        returns,
        masks,
    )

    result = engine.observed()

    assert np.all(
        result.volatility[0, :, 0] == 0
    )

    assert np.isnan(
        result.sharpe[0, :, 0]
    ).all()

    assert np.isnan(
        result.deltas[0, :, :, 1]
    ).all()


def test_identical_strategies(dataset):

    returns, masks = dataset

    returns[:, 1] = returns[:, 0]

    engine = RegimeBootstrapEngine(
        returns,
        masks,
    )

    result = engine.observed()

    np.testing.assert_allclose(
        result.deltas[0, :, 0],
        0,
        atol=1e-12,
    )


@pytest.mark.parametrize("invalid", [
    np.nan,
    np.inf,
    -np.inf,
    -1.0,
    -1.1,
])
def test_invalid_returns(dataset, invalid):

    returns, masks = dataset

    returns[0, 0] = invalid

    with pytest.raises(ValueError):
        RegimeBootstrapEngine(returns, masks)


@pytest.mark.parametrize("counts", [
    np.zeros((1, 120), dtype=int),
    np.ones((1, 119), dtype=int),
    np.ones((1, 120), dtype=float),
    np.full((1, 120), -1, dtype=int),
])
def test_invalid_counts(dataset, counts):

    returns, masks = dataset

    engine = RegimeBootstrapEngine(
        returns,
        masks,
    )

    with pytest.raises(ValueError):
        engine.evaluate_counts(counts)


def test_input_immutability(dataset):

    returns, masks = dataset

    original_returns = returns.copy()
    original_masks = masks.copy()

    engine = RegimeBootstrapEngine(
        returns,
        masks,
    )

    engine.observed()

    np.testing.assert_array_equal(
        returns,
        original_returns,
    )

    np.testing.assert_array_equal(
        masks,
        original_masks,
    )
