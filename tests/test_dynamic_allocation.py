"""Dynamic passive allocation regression tests."""

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.backtesting.allocation import (
    dynamic_passive_allocation,
    walk_forward_allocations,
)

from atr_quant_ml.backtesting.comparison import (
    passive_allocation,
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
        name="asset_return",
    )


@pytest.fixture
def allocations(returns):

    return pd.Series(
        [0.25, 0.25, 0.50, 0.50, 0.75],
        index=returns.index,
    )


@pytest.mark.parametrize(
    "weight",
    [0.0, 0.25, 0.50, 0.75, 1.0],
)
@pytest.mark.parametrize(
    "cost",
    [0.0, 7.0, 50.0],
)
def test_constant_allocation_equivalence(
    returns, weight, cost
):

    expected, expected_metrics = passive_allocation(
        returns,
        weight,
        commission_bps=cost,
        slippage_bps=0,
    )

    actual, metrics = dynamic_passive_allocation(
        returns,
        pd.Series(weight, index=returns.index),
        commission_bps=cost,
        slippage_bps=0,
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=False,
        rtol=1e-12,
        atol=1e-12,
    )

    for key in expected_metrics:

        if expected_metrics[key] is None:
            assert metrics[key] is None
        else:
            assert metrics[key] == pytest.approx(
                expected_metrics[key],
                nan_ok=True,
            )


def test_dynamic_gross_returns(
    returns, allocations
):

    frame, _ = dynamic_passive_allocation(
        returns, allocations
    )

    np.testing.assert_allclose(
        frame["gross_return"],
        returns * allocations,
    )


def test_initial_turnover(
    returns, allocations
):

    frame, _ = dynamic_passive_allocation(
        returns, allocations
    )

    assert frame["turnover"].iloc[0] == 0.25


def test_rebalance_after_drift(
    returns, allocations
):

    frame, _ = dynamic_passive_allocation(
        returns, allocations
    )

    previous = (
        0.25 * 1.01 / (1 + 0.25 * 0.01)
    )

    assert frame["turnover"].iloc[1] == pytest.approx(
        abs(0.25 - previous)
    )


def test_fold_transition_no_liquidation(
    returns, allocations
):

    frame, _ = dynamic_passive_allocation(
        returns, allocations
    )

    previous = (
        0.25 * 0.98 / (1 - 0.25 * 0.02)
    )

    assert frame["turnover"].iloc[2] == pytest.approx(
        abs(0.50 - previous)
    )


def test_terminal_liquidation(
    returns, allocations
):

    frame, metrics = dynamic_passive_allocation(
        returns, allocations
    )

    expected = (
        0.75 * 1.02 / (1 + 0.75 * 0.02)
    )

    assert metrics["terminal_turnover"] == pytest.approx(
        expected
    )

    assert metrics["terminal_cost"] == pytest.approx(
        expected * 0.0007
    )

    assert metrics["final_position"] == 0


def test_no_terminal_liquidation(
    returns, allocations
):

    frame, metrics = dynamic_passive_allocation(
        returns,
        allocations,
        liquidate_final=False,
    )

    assert metrics["terminal_turnover"] == 0
    assert metrics["terminal_cost"] == 0
    assert metrics["final_position"] > 0


def test_terminal_cost_equivalence(
    returns, allocations
):

    closed, metrics = dynamic_passive_allocation(
        returns, allocations
    )

    opened, _ = dynamic_passive_allocation(
        returns,
        allocations,
        liquidate_final=False,
    )

    assert closed["equity"].iloc[-1] == pytest.approx(
        opened["equity"].iloc[-1]
        * (1 - metrics["terminal_cost"])
    )


def test_exposure_metric(
    returns, allocations
):

    _, metrics = dynamic_passive_allocation(
        returns, allocations
    )

    assert metrics["market_exposure"] == pytest.approx(
        allocations.mean()
    )


def test_future_return_invariance(
    returns, allocations
):

    original, _ = dynamic_passive_allocation(
        returns, allocations
    )

    modified = returns.copy()
    modified.iloc[-1] = -0.50

    changed, _ = dynamic_passive_allocation(
        modified, allocations
    )

    pd.testing.assert_frame_equal(
        original.iloc[:-1],
        changed.iloc[:-1],
    )


def test_future_allocation_invariance(
    returns, allocations
):

    original, _ = dynamic_passive_allocation(
        returns, allocations
    )

    modified = allocations.copy()
    modified.iloc[-1] = 0.10

    changed, _ = dynamic_passive_allocation(
        returns, modified
    )

    pd.testing.assert_frame_equal(
        original.iloc[:-1],
        changed.iloc[:-1],
    )


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, np.nan, np.inf, -np.inf],
)
def test_invalid_allocations(
    returns, allocations, value
):

    allocations.iloc[0] = value

    with pytest.raises(ValueError):
        dynamic_passive_allocation(
            returns, allocations
        )


@pytest.mark.parametrize(
    "value",
    [-1.0, -1.1, np.nan, np.inf],
)
def test_invalid_returns(
    returns, allocations, value
):

    returns.iloc[0] = value

    with pytest.raises(ValueError):
        dynamic_passive_allocation(
            returns, allocations
        )


def test_misaligned_dates(
    returns, allocations
):

    with pytest.raises(ValueError):
        dynamic_passive_allocation(
            returns, allocations[::-1]
        )


def test_empty_inputs(
    returns, allocations
):

    with pytest.raises(ValueError):
        dynamic_passive_allocation(
            returns.iloc[:0],
            allocations.iloc[:0],
        )


@pytest.mark.parametrize(
    "capital",
    [0, -1, np.nan, np.inf],
)
def test_invalid_capital(
    returns, allocations, capital
):

    with pytest.raises(ValueError):
        dynamic_passive_allocation(
            returns,
            allocations,
            initial_capital=capital,
        )


@pytest.mark.parametrize(
    "cost",
    [-1, np.nan, np.inf, 10000],
)
def test_invalid_costs(
    returns, allocations, cost
):

    with pytest.raises(ValueError):
        dynamic_passive_allocation(
            returns,
            allocations,
            commission_bps=cost,
        )


@pytest.fixture
def folds(returns):

    return pd.Series(
        [2, 2, 3, 3, 4],
        index=returns.index,
    )


@pytest.fixture
def selections():

    return pd.DataFrame({
        "validation_fold": [2, 3, 4],
        "calibration_selected_exposure": [
            0.40, 0.20, 0.60
        ],
    })


def test_walk_forward_mapping(
    folds, selections
):

    actual = walk_forward_allocations(
        folds, selections
    )

    np.testing.assert_allclose(
        actual,
        [0.40, 0.40, 0.20, 0.20, 0.60],
    )

    assert actual.index.equals(folds.index)


def test_missing_fold(folds, selections):

    with pytest.raises(ValueError):
        walk_forward_allocations(
            folds, selections.iloc[:-1]
        )


def test_duplicate_fold(folds, selections):

    invalid = pd.concat([
        selections,
        selections.iloc[:1],
    ])

    with pytest.raises(ValueError):
        walk_forward_allocations(
            folds, invalid
        )


def test_unsorted_folds(folds, selections):

    folds.iloc[1] = 4

    with pytest.raises(ValueError):
        walk_forward_allocations(
            folds, selections
        )


def test_missing_exposure(folds, selections):

    selections.iloc[0, 1] = np.nan

    with pytest.raises(ValueError):
        walk_forward_allocations(
            folds, selections
        )


def test_invalid_exposure(folds, selections):

    selections.iloc[0, 1] = 1.50

    with pytest.raises(ValueError):
        walk_forward_allocations(
            folds, selections
        )


def test_future_fold_invariance(
    folds, selections
):

    original = walk_forward_allocations(
        folds, selections
    )

    modified = selections.copy()
    modified.iloc[-1, 1] = 0.90

    changed = walk_forward_allocations(
        folds, modified
    )

    pd.testing.assert_series_equal(
        original.loc[folds < 4],
        changed.loc[folds < 4],
    )


def test_no_input_mutation(
    returns, allocations
):

    original_returns = returns.copy()
    original_allocations = allocations.copy()

    dynamic_passive_allocation(
        returns, allocations
    )

    pd.testing.assert_series_equal(
        returns, original_returns
    )

    pd.testing.assert_series_equal(
        allocations, original_allocations
    )
