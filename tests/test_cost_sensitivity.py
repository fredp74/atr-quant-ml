import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.backtesting.sensitivity import (
    evaluate_cost,
    reconstruct_returns,
    validate_reference,
)


@pytest.fixture
def daily():
    gross = np.array([0.01, -0.02, 0.03])
    turnover = np.array([1.0, 0.0, 1.0])
    entry = np.array([0.0007, 0.0, 0.0])
    exit_cost = np.array([0.0, 0.0, 0.0007])

    net = (
        (1.0 - entry)
        * (1.0 + gross)
        * (1.0 - exit_cost)
        - 1.0
    )

    return pd.DataFrame({
        "gross_return": gross,
        "turnover": turnover,
        "cost": entry,
        "net_return": net,
        "position": [1.0, 1.0, 1.0],
        "equity": 100000 * np.cumprod(1.0 + net),
    })


def test_zero_cost(daily):
    result = reconstruct_returns(daily, 0)

    np.testing.assert_allclose(
        result,
        daily["gross_return"],
        atol=1e-12,
    )


def test_reference_reproduction(daily):
    validate_reference(daily)


def test_entry_cost(daily):
    result = reconstruct_returns(daily, 10)

    expected = (1 - 0.001) * 1.01 - 1

    assert result.iloc[0] == pytest.approx(expected)


def test_terminal_liquidation(daily):
    result = reconstruct_returns(daily, 10)

    expected = 1.03 * (1 - 0.001) - 1

    assert result.iloc[-1] == pytest.approx(expected)


def test_cost_monotonicity(daily):
    capitals = []

    for cost in [0, 7, 20, 50, 100]:
        _, metrics = evaluate_cost(daily, cost)
        capitals.append(metrics["final_equity"])

    assert all(
        a > b for a, b in zip(capitals, capitals[1:])
    )


def test_no_turnover_no_cost(daily):
    result = reconstruct_returns(daily, 100)

    assert result.iloc[1] == pytest.approx(-0.02)


def test_negative_cost(daily):
    with pytest.raises(ValueError):
        reconstruct_returns(daily, -1)


def test_missing_column(daily):
    with pytest.raises(ValueError):
        reconstruct_returns(
            daily.drop(columns="turnover"),
            7,
        )


def test_reference_mismatch(daily):
    daily.loc[0, "net_return"] = 0.50

    with pytest.raises(AssertionError):
        validate_reference(daily)
