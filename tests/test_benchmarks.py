import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.backtesting.benchmarks import (
    constant_exposure_returns,
    benchmark_equity,
)


def test_full_exposure():
    returns = pd.Series([0.01, -0.02, 0.03])

    result = constant_exposure_returns(returns, 1.0)

    np.testing.assert_allclose(result, returns)


def test_zero_exposure():
    returns = pd.Series([0.01, -0.02, 0.03])

    result = constant_exposure_returns(returns, 0.0)

    np.testing.assert_allclose(result, 0.0)


def test_partial_exposure():
    returns = pd.Series([0.02, -0.04])

    result = constant_exposure_returns(returns, 0.5)

    np.testing.assert_allclose(result, [0.01, -0.02])


def test_cash_interest():
    returns = pd.Series([0.0] * 252)

    result = constant_exposure_returns(
        returns,
        exposure=0.0,
        cash_annual_rate=0.04,
    )

    equity = benchmark_equity(result)

    assert equity.iloc[-1] == pytest.approx(104000)


def test_benchmark_compounding():
    returns = pd.Series([0.1, -0.1])

    equity = benchmark_equity(returns)

    assert equity.iloc[-1] == pytest.approx(99000)


@pytest.mark.parametrize("exposure", [-0.1, 1.1, float("nan")])
def test_invalid_exposure(exposure):
    with pytest.raises(ValueError):
        constant_exposure_returns(
            pd.Series([0.01]),
            exposure,
        )
