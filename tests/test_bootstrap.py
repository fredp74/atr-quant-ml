import numpy as np
import pytest

from atr_quant_ml.risk.bootstrap import (
    bootstrap_indices,
    moving_block_indices,
    stationary_bootstrap_indices,
    paired_bootstrap_sample,
)


@pytest.mark.parametrize(
    "method", ["moving", "stationary"]
)
def test_sample_length(method):
    rng = np.random.default_rng(42)
    idx = bootstrap_indices(1000, 21, rng, method)
    assert len(idx) == 1000


@pytest.mark.parametrize(
    "method", ["moving", "stationary"]
)
def test_index_bounds(method):
    rng = np.random.default_rng(42)
    idx = bootstrap_indices(1000, 63, rng, method)
    assert idx.min() >= 0
    assert idx.max() < 1000


@pytest.mark.parametrize(
    "method", ["moving", "stationary"]
)
def test_reproducibility(method):
    a = bootstrap_indices(
        1000, 21, np.random.default_rng(42), method
    )
    b = bootstrap_indices(
        1000, 21, np.random.default_rng(42), method
    )
    np.testing.assert_array_equal(a, b)


def test_moving_block_continuity():
    idx = moving_block_indices(
        1000, 20, np.random.default_rng(42)
    )
    blocks = idx.reshape(-1, 20)
    assert np.all(np.diff(blocks, axis=1) == 1)


def test_full_length_moving_block():
    idx = moving_block_indices(
        100, 100, np.random.default_rng(42)
    )
    np.testing.assert_array_equal(idx, np.arange(100))


def test_stationary_block_continuity():
    n = 10000
    idx = stationary_bootstrap_indices(
        n, 21, np.random.default_rng(42)
    )
    continuation = (
        (idx[1:] - idx[:-1]) % n == 1
    ).mean()
    assert 0.90 < continuation < 0.99


@pytest.mark.parametrize(
    "method", ["moving", "stationary"]
)
def test_paired_sampling(method):
    strategy = np.arange(1000) / 10000
    benchmark = strategy * 2

    a, b = paired_bootstrap_sample(
        strategy,
        benchmark,
        21,
        np.random.default_rng(42),
        method,
    )

    np.testing.assert_allclose(b, a * 2)


@pytest.mark.parametrize("block_size", [0, -1, 101, 2.5])
def test_invalid_block_size(block_size):
    with pytest.raises(ValueError):
        bootstrap_indices(
            100, block_size, np.random.default_rng(42)
        )


def test_invalid_method():
    with pytest.raises(ValueError):
        bootstrap_indices(
            100, 21,
            np.random.default_rng(42),
            "unknown",
        )


def test_mismatched_returns():
    with pytest.raises(ValueError):
        paired_bootstrap_sample(
            np.zeros(100),
            np.zeros(99),
            21,
            np.random.default_rng(42),
        )


def test_nonfinite_returns():
    strategy = np.zeros(100)
    strategy[0] = np.nan

    with pytest.raises(ValueError):
        paired_bootstrap_sample(
            strategy,
            np.zeros(100),
            21,
            np.random.default_rng(42),
        )


def test_invalid_financial_returns():
    strategy = np.zeros(100)
    strategy[0] = -1.0

    with pytest.raises(ValueError):
        paired_bootstrap_sample(
            strategy,
            np.zeros(100),
            21,
            np.random.default_rng(42),
        )
