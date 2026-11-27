import numpy as np
import pytest

from atr_quant_ml.risk.portfolio_inference import (
    portfolio_statistics,
    paired_deltas,
    bootstrap_portfolios,
    holm_adjust,
    summarize_distribution,
)


def sample():
    rng = np.random.default_rng(42)
    market = rng.normal(0.0004, 0.01, 200)

    return np.column_stack([
        market * 0.75,
        market,
        market * 0.50,
    ])


def test_statistics():
    x = sample()
    result = portfolio_statistics(x)

    np.testing.assert_allclose(
        result[:, 0],
        np.prod(1 + x, axis=0)
        ** (252 / len(x)) - 1,
    )

    np.testing.assert_allclose(
        result[:, 1],
        x.mean(axis=0)
        / x.std(axis=0)
        * np.sqrt(252),
    )


def test_identical_portfolios():
    x = sample()
    identical = x[:, [0, 0]]

    np.testing.assert_array_equal(
        paired_deltas(identical),
        np.zeros((1, 3)),
    )


@pytest.mark.parametrize(
    "method", ["moving", "stationary"]
)
def test_bootstrap_reproducibility(method):
    x = sample()

    a, b = bootstrap_portfolios(
        x, method, 21, 100, 42
    )

    c, d = bootstrap_portfolios(
        x, method, 21, 100, 42
    )

    np.testing.assert_array_equal(a, c)
    np.testing.assert_array_equal(b, d)

    assert b.shape == (100, 2, 3)


@pytest.mark.parametrize(
    "method", ["moving", "stationary"]
)
def test_joint_resampling(method):
    x = sample()[:, [0, 0]]

    _, distribution = bootstrap_portfolios(
        x, method, 21, 100, 42
    )

    np.testing.assert_array_equal(
        distribution,
        np.zeros((100, 1, 3)),
    )


def test_holm():
    np.testing.assert_allclose(
        holm_adjust([0.01, 0.04, 0.03, 1.0]),
        [0.04, 0.09, 0.09, 1.0],
    )


def test_holm_order():
    p = np.array([0.2, 0.01, 0.05])

    adjusted = holm_adjust(p)

    assert (adjusted >= p).all()


def test_zero_difference():
    result = summarize_distribution(
        0.0, np.zeros(100)
    )

    assert result["testable"]
    assert result["p_value"] == 1
    assert result["ci_lower"] == 0
    assert result["ci_upper"] == 0


def test_finite_resolution():
    result = summarize_distribution(
        1.0, np.ones(100)
    )

    assert result["p_value"] == 1 / 101


def test_invalid_replication():
    result = summarize_distribution(
        0.1, [0.1, np.nan, 0.2]
    )

    assert not result["testable"]
    assert result["invalid_replications"] == 1
    assert np.isnan(result["p_value"])


def test_zero_volatility():
    result = portfolio_statistics(
        np.zeros((100, 2))
    )

    assert np.isnan(result[:, 1]).all()


@pytest.mark.parametrize(
    "value", [-1, -2, np.inf, np.nan]
)
def test_invalid_returns(value):
    x = sample()
    x[0, 0] = value

    with pytest.raises(ValueError):
        portfolio_statistics(x)
