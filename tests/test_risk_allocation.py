import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.backtesting.risk_allocation import (
    estimate_causal_volatility,
    volatility_target_allocations,
)
from atr_quant_ml.backtesting.allocation import (
    dynamic_passive_allocation,
)


def market_returns():
    rng = np.random.default_rng(42)

    return pd.Series(
        rng.normal(0.0003, 0.01, 150),
        index=pd.bdate_range(
            "2020-01-01", periods=150
        ),
    )


def test_target_allocation():
    signal = pd.Series([1, 1, 1, 0, 1])

    volatility = pd.Series([
        0.10, 0.15, 0.30, 0.30, np.nan
    ])

    result = volatility_target_allocations(
        signal, volatility
    )

    np.testing.assert_allclose(
        result, [1, 1, 0.5, 0, 0]
    )


def test_maximum_allocation():
    result = volatility_target_allocations(
        pd.Series([1, 1]),
        pd.Series([0.01, 0.30]),
        maximum_allocation=0.80,
    )

    np.testing.assert_allclose(
        result, [0.80, 0.50]
    )


def test_zero_volatility():
    result = volatility_target_allocations(
        pd.Series([1]),
        pd.Series([0.0]),
    )

    assert result.iloc[0] == 1.0


def test_causal_warmup():
    risk = estimate_causal_volatility(
        market_returns()
    )

    assert risk.iloc[:22].isna().all()
    assert risk.iloc[22:].notna().all()


def test_no_future_information():
    returns = market_returns()

    original = estimate_causal_volatility(returns)

    modified = returns.copy()
    modified.iloc[80:] = 0.20

    changed = estimate_causal_volatility(modified)

    pd.testing.assert_series_equal(
        original.iloc[:82],
        changed.iloc[:82],
    )


def test_prefix_invariance():
    returns = market_returns()

    full = estimate_causal_volatility(returns)

    prefix = estimate_causal_volatility(
        returns.iloc[:100]
    )

    pd.testing.assert_series_equal(
        full.iloc[:100], prefix
    )


@pytest.mark.parametrize(
    "signal", [-1, 0.5, 2, np.nan]
)
def test_invalid_signal(signal):
    with pytest.raises(ValueError):
        volatility_target_allocations(
            pd.Series([signal]),
            pd.Series([0.20]),
        )


@pytest.mark.parametrize(
    "risk", [-0.10, np.inf, -np.inf]
)
def test_invalid_volatility(risk):
    with pytest.raises(ValueError):
        volatility_target_allocations(
            pd.Series([1]),
            pd.Series([risk]),
        )


@pytest.mark.parametrize(
    "parameters",
    [
        {"target_volatility": 0},
        {"target_volatility": np.nan},
        {"target_volatility": True},
        {"maximum_allocation": 1.1},
        {"maximum_allocation": -0.1},
        {"volatility_floor": 0},
    ],
)
def test_invalid_parameters(parameters):
    with pytest.raises(ValueError):
        volatility_target_allocations(
            pd.Series([1]),
            pd.Series([0.20]),
            **parameters,
        )


def test_index_mismatch():
    with pytest.raises(ValueError):
        volatility_target_allocations(
            pd.Series([1], index=[0]),
            pd.Series([0.20], index=[1]),
        )


def test_execution_integration():
    returns = market_returns()

    risk = estimate_causal_volatility(returns)

    signal = pd.Series(
        1.0, index=returns.index
    )

    weights = volatility_target_allocations(
        signal, risk
    )

    daily, metrics = dynamic_passive_allocation(
        returns,
        weights,
        commission_bps=5,
        slippage_bps=2,
    )

    assert daily.index.equals(returns.index)
    assert daily["position"].between(0, 1).all()
    assert np.isfinite(daily["net_return"]).all()
    assert metrics["final_position"] == 0.0

    np.testing.assert_allclose(
        daily["gross_return"],
        weights * returns,
    )
