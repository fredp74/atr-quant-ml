import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.regimes.classification import (
    build_causal_market_frame,
)


@pytest.fixture
def returns():
    return pd.Series(
        [0.10, -0.10, 0.05, 0.02, -0.03],
        index=pd.bdate_range("2020-01-01", periods=5),
    )


def test_index_preserved(returns):
    result = build_causal_market_frame(returns)
    assert result.index.equals(returns.index)


def test_columns(returns):
    result = build_causal_market_frame(returns)
    assert list(result.columns) == [
        "known_return",
        "market_index",
        "running_peak",
        "market_drawdown",
    ]


def test_information_lag(returns):
    result = build_causal_market_frame(returns)
    assert result["known_return"].iloc[:2].isna().all()
    assert result["known_return"].iloc[2] == pytest.approx(0.10)


def test_reconstructed_index(returns):
    result = build_causal_market_frame(returns)
    assert result["market_index"].iloc[2] == pytest.approx(110)
    assert result["market_index"].iloc[3] == pytest.approx(99)
    assert result["market_index"].iloc[4] == pytest.approx(103.95)


def test_drawdown(returns):
    result = build_causal_market_frame(returns)
    assert result["market_drawdown"].iloc[3] == pytest.approx(-0.10)


def test_initial_loss():
    data = pd.Series(
        [-0.10, 0.02, 0.03],
        index=pd.bdate_range("2020-01-01", periods=3),
    )
    result = build_causal_market_frame(data)
    assert result["market_drawdown"].iloc[2] == pytest.approx(-0.10)


def test_no_future_information(returns):
    original = build_causal_market_frame(returns)

    modified = returns.copy()
    modified.iloc[2:] = 0.50

    changed = build_causal_market_frame(modified)

    pd.testing.assert_frame_equal(
        original.iloc[:4],
        changed.iloc[:4],
    )


def test_prefix_invariance(returns):
    full = build_causal_market_frame(returns)
    partial = build_causal_market_frame(returns.iloc[:4])

    pd.testing.assert_frame_equal(
        full.iloc[:4],
        partial,
    )


def test_custom_initial_value(returns):
    result = build_causal_market_frame(
        returns,
        initial_index_value=1000,
    )
    assert result["market_index"].iloc[2] == pytest.approx(1100)


def test_longer_lag(returns):
    result = build_causal_market_frame(
        returns,
        information_lag=3,
    )
    assert result["known_return"].iloc[:3].isna().all()
    assert result["known_return"].iloc[3] == pytest.approx(0.10)


@pytest.mark.parametrize("lag", [0, 1, -1, 2.5, True])
def test_invalid_lag(returns, lag):
    with pytest.raises(ValueError):
        build_causal_market_frame(
            returns,
            information_lag=lag,
        )


@pytest.mark.parametrize(
    "value", [0, -100, np.nan, np.inf, True]
)
def test_invalid_initial_value(returns, value):
    with pytest.raises(ValueError):
        build_causal_market_frame(
            returns,
            initial_index_value=value,
        )


@pytest.mark.parametrize(
    "value", [np.nan, np.inf, -np.inf, -1.0, -1.5]
)
def test_invalid_returns(returns, value):
    returns.iloc[0] = value

    with pytest.raises(ValueError):
        build_causal_market_frame(returns)


def test_duplicate_dates(returns):
    returns.index = pd.DatetimeIndex(
        [returns.index[0]] * len(returns)
    )

    with pytest.raises(ValueError):
        build_causal_market_frame(returns)


def test_unsorted_dates(returns):
    with pytest.raises(ValueError):
        build_causal_market_frame(returns.iloc[::-1])


def test_empty_series(returns):
    with pytest.raises(ValueError):
        build_causal_market_frame(returns.iloc[:0])


def test_invalid_index(returns):
    with pytest.raises(TypeError):
        build_causal_market_frame(
            returns.reset_index(drop=True)
        )


def test_invalid_input():
    with pytest.raises(TypeError):
        build_causal_market_frame([0.01, 0.02])


def test_missing_date(returns):
    dates = returns.index.tolist()
    dates[0] = pd.NaT
    returns.index = pd.DatetimeIndex(dates)

    with pytest.raises(ValueError):
        build_causal_market_frame(returns)
