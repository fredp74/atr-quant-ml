"""Tests for execution-aligned policy backtesting."""

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.signals import SignalPolicy

from atr_quant_ml.backtesting.policy import (
    backtest_positions,
    run_policy_backtest,
)


def test_all_cash():
    asset = pd.Series([0.01, -0.02, 0.03])
    position = pd.Series([0, 0, 0])

    frame, metrics = backtest_positions(
        asset, position
    )

    assert frame["net_return"].sum() == 0
    assert frame["equity"].iloc[-1] == 100000
    assert metrics["turnover"] == 0


def test_all_long_without_costs():
    asset = pd.Series([0.01, -0.02, 0.03])
    position = pd.Series([1, 1, 1])

    frame, metrics = backtest_positions(
        asset,
        position,
        commission_bps=0,
        slippage_bps=0,
    )

    np.testing.assert_allclose(
        frame["net_return"], asset
    )

    assert metrics["turnover"] == 2


def test_no_execution_shift():
    asset = pd.Series([0.10, -0.10, 0.05])
    position = pd.Series([1, 0, 1])

    frame, _ = backtest_positions(
        asset,
        position,
        commission_bps=0,
        slippage_bps=0,
    )

    np.testing.assert_allclose(
        frame["net_return"],
        [0.10, 0.0, 0.05],
    )


def test_entry_cost():
    asset = pd.Series([0.10, 0.0])
    position = pd.Series([1, 1])

    frame, _ = backtest_positions(
        asset, position
    )

    expected = (1 - 0.0007) * 1.10 - 1

    assert frame["net_return"].iloc[0] == (
        pytest.approx(expected)
    )


def test_terminal_liquidation():
    asset = pd.Series([0.01, 0.02])
    position = pd.Series([1, 1])

    frame, metrics = backtest_positions(
        asset, position
    )

    expected = 1.02 * (1 - 0.0007) - 1

    assert frame["net_return"].iloc[-1] == (
        pytest.approx(expected)
    )

    assert metrics["terminal_turnover"] == 1
    assert metrics["terminal_cost"] == pytest.approx(
        0.0007
    )

    assert metrics["final_position"] == 0


def test_no_terminal_liquidation():
    asset = pd.Series([0.01, 0.02])
    position = pd.Series([1, 1])

    frame, metrics = backtest_positions(
        asset,
        position,
        liquidate_final=False,
    )

    assert frame["net_return"].iloc[-1] == (
        pytest.approx(0.02)
    )

    assert metrics["turnover"] == 1
    assert metrics["final_position"] == 1


def test_single_observation_entry_and_exit():
    asset = pd.Series([0.02])
    position = pd.Series([1])

    frame, metrics = backtest_positions(
        asset, position
    )

    expected = (
        (1 - 0.0007)
        * 1.02
        * (1 - 0.0007)
        - 1
    )

    assert frame["net_return"].iloc[0] == (
        pytest.approx(expected)
    )

    assert metrics["turnover"] == 2


def test_initial_position_long():
    asset = pd.Series([0.01, 0.02])
    position = pd.Series([1, 1])

    frame, metrics = backtest_positions(
        asset,
        position,
        initial_position=1,
        liquidate_final=False,
    )

    assert metrics["turnover"] == 0

    np.testing.assert_allclose(
        frame["net_return"], asset
    )


def test_initial_position_exit():
    asset = pd.Series([0.01, 0.02])
    position = pd.Series([0, 0])

    frame, metrics = backtest_positions(
        asset,
        position,
        initial_position=1,
    )

    assert metrics["turnover"] == 1

    assert frame["net_return"].iloc[0] == (
        pytest.approx(-0.0007)
    )


def test_exposure():
    asset = pd.Series([0.01] * 4)
    position = pd.Series([1, 0, 1, 0])

    _, metrics = backtest_positions(
        asset, position
    )

    assert metrics["market_exposure"] == 0.5


def test_chunk_execution_continuity():
    asset = pd.Series([
        0.01, -0.02, 0.03, 0.01, -0.01, 0.02
    ])

    position = pd.Series([0, 1, 1, 1, 0, 1])

    full, full_metrics = backtest_positions(
        asset, position
    )

    first, first_metrics = backtest_positions(
        asset.iloc[:3],
        position.iloc[:3],
        liquidate_final=False,
    )

    second, second_metrics = backtest_positions(
        asset.iloc[3:],
        position.iloc[3:],
        initial_position=int(
            first_metrics["final_position"]
        ),
        initial_capital=first["equity"].iloc[-1],
    )

    combined = pd.concat([first, second])

    np.testing.assert_allclose(
        combined["net_return"],
        full["net_return"],
    )

    np.testing.assert_allclose(
        combined["equity"],
        full["equity"],
    )

    assert (
        first_metrics["turnover"]
        + second_metrics["turnover"]
        == full_metrics["turnover"]
    )


def test_default_policy():
    p = pd.Series([0.40, 0.60, 0.70, 0.50])
    asset = pd.Series([0.01, 0.02, -0.01, 0.03])

    frame, _ = run_policy_backtest(p, asset)

    assert frame["position"].tolist() == [
        0, 1, 1, 0
    ]


def test_combined_policy():
    p = pd.Series([
        0.40, 0.65, 0.62, 0.55,
        0.40, 0.39, 0.38, 0.37,
    ])

    asset = pd.Series([0.01] * len(p))

    policy = SignalPolicy(
        exit_threshold=0.45,
        entry_confirmation=2,
        min_holding_period=4,
    )

    frame, _ = run_policy_backtest(
        p, asset, policy
    )

    assert frame["position"].tolist() == [
        0, 0, 1, 1, 1, 1, 0, 0
    ]


def test_policy_prefix_causality():
    rng = np.random.default_rng(42)

    p = pd.Series(rng.random(200))
    asset = pd.Series(rng.normal(0, 0.01, 200))

    policy = SignalPolicy(
        exit_threshold=0.45,
        entry_confirmation=3,
        min_holding_period=5,
    )

    full, _ = run_policy_backtest(
        p, asset, policy,
        liquidate_final=False,
    )

    prefix, _ = run_policy_backtest(
        p.iloc[:100],
        asset.iloc[:100],
        policy,
        liquidate_final=False,
    )

    pd.testing.assert_frame_equal(
        prefix, full.iloc[:100]
    )


def test_misaligned_timestamps():
    asset = pd.Series([0.01, 0.02], index=[1, 2])
    position = pd.Series([0, 1], index=[2, 3])

    with pytest.raises(ValueError):
        backtest_positions(asset, position)


def test_duplicate_timestamps():
    asset = pd.Series([0.01, 0.02], index=[1, 1])
    position = pd.Series([0, 1], index=[1, 1])

    with pytest.raises(ValueError):
        backtest_positions(asset, position)


def test_unsorted_timestamps():
    asset = pd.Series([0.01, 0.02], index=[2, 1])
    position = pd.Series([0, 1], index=[2, 1])

    with pytest.raises(ValueError):
        backtest_positions(asset, position)


@pytest.mark.parametrize(
    "value", [np.nan, np.inf, -np.inf, -1.0, -1.1]
)
def test_invalid_asset_return(value):
    with pytest.raises(ValueError):
        backtest_positions(
            pd.Series([0.01, value]),
            pd.Series([0, 1]),
        )


@pytest.mark.parametrize(
    "value", [np.nan, np.inf, -1, 2, 0.5]
)
def test_invalid_position(value):
    with pytest.raises(ValueError):
        backtest_positions(
            pd.Series([0.01, 0.02]),
            pd.Series([0, value]),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"commission_bps": -1},
        {"slippage_bps": -1},
        {"commission_bps": np.nan},
        {"slippage_bps": np.inf},
        {"commission_bps": 10000},
        {"initial_capital": 0},
        {"initial_capital": -1},
        {"initial_capital": np.nan},
        {"initial_position": -1},
        {"initial_position": 2},
        {"liquidate_final": "yes"},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        backtest_positions(
            pd.Series([0.01, 0.02]),
            pd.Series([0, 1]),
            **kwargs,
        )


def test_empty_input():
    with pytest.raises(ValueError):
        backtest_positions(
            pd.Series(dtype=float),
            pd.Series(dtype=float),
        )


def test_input_not_modified():
    asset = pd.Series([0.01, 0.02])
    position = pd.Series([0, 1])

    original_asset = asset.copy()
    original_position = position.copy()

    backtest_positions(asset, position)

    pd.testing.assert_series_equal(
        asset, original_asset
    )

    pd.testing.assert_series_equal(
        position, original_position
    )
