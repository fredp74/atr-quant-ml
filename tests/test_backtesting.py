import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.backtesting import run_backtest
from atr_quant_ml.risk import (
    equity_curve,
    drawdown,
    performance_metrics,
)


@pytest.fixture
def market():

    dates = pd.bdate_range(
        "2020-01-01", periods=100
    )

    return pd.DataFrame({
        "Open": 100 * 1.001 ** np.arange(100),
    }, index=dates)


def test_equity_compounding():

    returns = pd.Series([0.10, -0.10])

    equity = equity_curve(returns, 100)

    assert equity.iloc[-1] == pytest.approx(99)


def test_drawdown():

    equity = pd.Series([100, 120, 90, 110])

    dd = drawdown(equity, 100)

    assert dd.min() == pytest.approx(-0.25)


def test_initial_drawdown():

    equity = pd.Series([90, 95, 100])

    dd = drawdown(equity, 100)

    assert dd.iloc[0] == pytest.approx(-0.10)


def test_next_open_execution(market):

    p = pd.Series(0.8, index=market.index)

    frame, _ = run_backtest(
        market,
        p,
        commission_bps=0,
        slippage_bps=0,
    )

    assert frame.index[0] == market.index[1]

    assert len(frame) == len(market) - 2

    assert frame["net_return"].iloc[0] == pytest.approx(
        market["Open"].iloc[2]
        / market["Open"].iloc[1]
        - 1
    )


def test_neutral_strategy(market):

    p = pd.Series(0.5, index=market.index)

    frame, metrics = run_backtest(market, p)

    assert (frame["position"] == 0).all()
    assert metrics["total_return"] == 0
    assert metrics["turnover"] == 0


def test_transaction_costs(market):

    p = pd.Series(0.8, index=market.index)

    frame, metrics = run_backtest(
        market,
        p,
        commission_bps=5,
        slippage_bps=2,
    )

    assert frame["cost"].iloc[0] == pytest.approx(
        0.0007
    )

    assert metrics["turnover"] == 2

    expected = (
        100000
        * (1 - 0.0007) ** 2
        * 1.001 ** len(frame)
    )

    assert metrics["final_equity"] == pytest.approx(
        expected
    )


def test_long_only(market):

    p = pd.Series(0.2, index=market.index)

    frame, _ = run_backtest(
        market, p, allow_short=False
    )

    assert (frame["position"] == 0).all()


def test_missing_prediction(market):

    p = pd.Series(0.8, index=market.index)
    p = p.drop(p.index[20])

    with pytest.raises(ValueError):
        run_backtest(market, p)


def test_performance_metrics():

    returns = pd.Series(
        [0.01, -0.02, 0.03, -0.01] * 63
    )

    metrics = performance_metrics(returns)

    assert metrics["observations"] == 252
    assert metrics["max_drawdown"] < 0
    assert metrics["annual_volatility"] > 0
    assert np.isfinite(metrics["sharpe"])
