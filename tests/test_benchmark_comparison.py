"""Tests for passive allocation benchmark diagnostics."""

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.backtesting.comparison import (
    passive_allocation,
    volatility_matched_weight,
)


@pytest.fixture
def returns():
    return pd.Series(
        [0.01, -0.02, 0.03, -0.01, 0.02],
        index=pd.date_range(
            "2020-01-01",
            periods=5,
            freq="B",
        ),
    )


def test_zero_allocation(returns):

    frame, metrics = passive_allocation(
        returns, 0.0
    )

    assert np.allclose(frame["net_return"], 0)
    assert metrics["final_equity"] == 100000
    assert metrics["turnover"] == 0


def test_full_allocation(returns):

    frame, metrics = passive_allocation(
        returns,
        1.0,
        commission_bps=0,
        slippage_bps=0,
    )

    assert np.allclose(
        frame["net_return"], returns
    )

    assert metrics["market_exposure"] == 1
    assert metrics["turnover"] == pytest.approx(2)


def test_half_allocation(returns):

    frame, metrics = passive_allocation(
        returns,
        0.5,
        commission_bps=0,
        slippage_bps=0,
    )

    assert np.allclose(
        frame["net_return"], returns * 0.5
    )

    assert metrics["market_exposure"] == 0.5


def test_rebalancing_turnover(returns):

    frame, metrics = passive_allocation(
        returns, 0.5
    )

    assert frame["turnover"].iloc[1] > 0
    assert metrics["turnover"] > 0


def test_costs_reduce_equity(returns):

    _, free = passive_allocation(
        returns,
        0.5,
        commission_bps=0,
        slippage_bps=0,
    )

    _, paid = passive_allocation(
        returns, 0.5
    )

    assert paid["final_equity"] < free["final_equity"]


def test_volatility_matching(returns):

    weight = volatility_matched_weight(
        returns, returns * 0.5
    )

    assert weight == pytest.approx(0.5)


def test_volatility_cap(returns):

    weight = volatility_matched_weight(
        returns, returns * 2
    )

    assert weight == 1.0


def test_invalid_allocation(returns):

    with pytest.raises(ValueError):
        passive_allocation(returns, 1.5)


def test_mismatched_dates(returns):

    shifted = returns.copy()

    shifted.index = shifted.index + pd.Timedelta(days=1)

    with pytest.raises(ValueError):
        volatility_matched_weight(
            returns, shifted
        )


def test_zero_asset_volatility(returns):

    with pytest.raises(ValueError):
        volatility_matched_weight(
            returns * 0, returns
        )


def test_full_allocation_costs(returns):

    frame, metrics = passive_allocation(
        returns,
        1.0,
        commission_bps=5,
        slippage_bps=2,
    )

    expected = (
        100000
        * (1 + returns).prod()
        * (1 - 0.0007) ** 2
    )

    assert metrics["final_equity"] == pytest.approx(expected)
