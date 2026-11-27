import numpy as np
import pytest

from atr_quant_ml.risk.data_integrity import (
    compare_asset_returns,
    validate_asset_consistency,
)


def market_returns():
    rng = np.random.default_rng(42)
    return rng.normal(0.0004, 0.01, 1000)


def validate(a, b):
    return validate_asset_consistency(
        a,
        b,
        atol=3e-6,
        max_cagr_difference_bps=0.001,
        min_correlation=0.99999999,
    )


def test_identical_returns():
    a = market_returns()

    result = validate(a, a)

    assert result["passed"]
    assert result["max_absolute_difference"] == 0
    assert result["correlation"] == 1
    assert result["cagr_difference_bps"] == 0


def test_small_numerical_differences():
    a = market_returns()

    b = a.copy()
    b[10] += 1e-6
    b[11] -= 1e-6

    result = validate(a, b)

    assert result["passed"]
    assert result["exact_differences"] == 2


def test_material_daily_difference():
    a = market_returns()

    b = a.copy()
    b[10] += 0.001

    result = validate(a, b)

    assert not result["passed"]
    assert "daily_return_tolerance" in result["failures"]


def test_accumulated_cagr_difference():
    a = market_returns()
    b = a + 1e-6

    result = validate(a, b)

    assert not result["passed"]
    assert "cagr_tolerance" in result["failures"]


def test_correlation_failure():
    a = market_returns()
    b = a[::-1]

    result = validate(a, b)

    assert not result["passed"]
    assert "correlation_threshold" in result["failures"]


def test_mismatched_lengths():
    with pytest.raises(ValueError):
        compare_asset_returns(
            np.zeros(100),
            np.zeros(99),
        )


def test_nonfinite_returns():
    a = market_returns()
    b = a.copy()
    b[0] = np.nan

    with pytest.raises(ValueError):
        compare_asset_returns(a, b)


def test_invalid_financial_returns():
    a = market_returns()
    b = a.copy()
    b[0] = -1

    with pytest.raises(ValueError):
        compare_asset_returns(a, b)


def test_original_returns_preserved():
    a = market_returns()
    b = a + 1e-7

    original_a = a.copy()
    original_b = b.copy()

    validate(a, b)

    np.testing.assert_array_equal(a, original_a)
    np.testing.assert_array_equal(b, original_b)


def test_invalid_tolerance():
    a = market_returns()

    with pytest.raises(ValueError):
        validate_asset_consistency(
            a, a,
            atol=-1,
            max_cagr_difference_bps=0.001,
            min_correlation=0.99999999,
        )


def test_constant_identical_series():
    a = np.zeros(100)

    result = validate(a, a)

    assert result["passed"]
    assert result["correlation"] == 1


def test_constant_different_series():
    a = np.zeros(100)
    b = np.full(100, 1e-7)

    result = validate(a, b)

    assert not result["passed"]
    assert "correlation_threshold" in result["failures"]
