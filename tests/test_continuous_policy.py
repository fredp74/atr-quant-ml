"""Tests for continuous policy execution."""

from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.signals import (
    SignalPolicy,
    PortfolioState,
    apply_signal_policy,
    apply_policy_segment,
)


def empty_history():
    return pd.Series(dtype=float)


def test_default_portfolio_state():

    state = PortfolioState()

    assert state.position == 0
    assert state.holding_age == 0


def test_immutable_state():

    state = PortfolioState()

    with pytest.raises(FrozenInstanceError):
        state.position = 1


@pytest.mark.parametrize(
    "position,age",
    [
        (-1, 0),
        (2, 0),
        (True, 1),
        (0.5, 0),
        (0, 1),
        (1, 0),
        (1, -1),
        (1, 1.5),
        (1, True),
    ],
)
def test_invalid_portfolio_state(position, age):

    with pytest.raises(ValueError):
        PortfolioState(position, age)


def test_empty_history_baseline():

    p = pd.Series([0.40, 0.60, 0.70, 0.50])

    result, state = apply_policy_segment(
        empty_history(),
        p,
        SignalPolicy(),
    )

    expected = apply_signal_policy(p)

    pd.testing.assert_frame_equal(
        result, expected
    )

    assert state == PortfolioState()


def test_initial_cash_entry():

    p = pd.Series([0.70, 0.80])

    result, state = apply_policy_segment(
        empty_history(),
        p,
        SignalPolicy(),
    )

    assert result["position"].tolist() == [1, 1]
    assert state == PortfolioState(1, 2)


def test_inherited_long_position():

    p = pd.Series([0.70, 0.80])

    result, state = apply_policy_segment(
        empty_history(),
        p,
        SignalPolicy(),
        PortfolioState(1, 3),
    )

    assert result["position"].tolist() == [1, 1]
    assert state == PortfolioState(1, 5)


def test_inherited_holding_age():

    p = pd.Series([0.40, 0.40, 0.40])

    result, state = apply_policy_segment(
        empty_history(),
        p,
        SignalPolicy(min_holding_period=5),
        PortfolioState(1, 3),
    )

    assert result["position"].tolist() == [1, 1, 0]
    assert state == PortfolioState()


def test_immediate_exit_when_eligible():

    p = pd.Series([0.40, 0.40])

    result, state = apply_policy_segment(
        empty_history(),
        p,
        SignalPolicy(min_holding_period=5),
        PortfolioState(1, 5),
    )

    assert result["position"].tolist() == [0, 0]
    assert state == PortfolioState()


def test_hysteresis_warmup():

    history = pd.Series(
        [0.40, 0.70],
        index=[0, 1],
    )

    p = pd.Series(
        [0.55, 0.50, 0.40],
        index=[2, 3, 4],
    )

    result, state = apply_policy_segment(
        history,
        p,
        SignalPolicy(exit_threshold=0.45),
    )

    assert result["raw_signal"].tolist() == [1, 1, 0]
    assert result["position"].tolist() == [1, 1, 0]


def test_persistence_warmup():

    history = pd.Series(
        [0.40, 0.70, 0.70],
        index=[0, 1, 2],
    )

    p = pd.Series(
        [0.70, 0.40],
        index=[3, 4],
    )

    result, state = apply_policy_segment(
        history,
        p,
        SignalPolicy(entry_confirmation=3),
    )

    assert result["position"].tolist() == [1, 0]


def test_no_theoretical_holding_age_inheritance():

    history = pd.Series(
        [0.70] * 10,
        index=range(10),
    )

    p = pd.Series(
        [0.70, 0.40, 0.40],
        index=range(10, 13),
    )

    result, state = apply_policy_segment(
        history,
        p,
        SignalPolicy(min_holding_period=5),
        PortfolioState(),
    )

    assert result["position"].tolist() == [1, 1, 1]
    assert state == PortfolioState(1, 3)


@pytest.mark.parametrize(
    "policy",
    [
        SignalPolicy(),
        SignalPolicy(exit_threshold=0.45),
        SignalPolicy(entry_confirmation=3),
        SignalPolicy(min_holding_period=5),
        SignalPolicy(
            exit_threshold=0.45,
            entry_confirmation=3,
            exit_confirmation=2,
            min_holding_period=5,
        ),
    ],
)
def test_chunk_continuity(policy):

    rng = np.random.default_rng(42)

    p = pd.Series(
        rng.random(500),
        index=pd.date_range(
            "2020-01-01",
            periods=500,
        ),
    )

    expected = apply_signal_policy(p, policy)

    state = PortfolioState()
    parts = []

    boundaries = [0, 17, 100, 251, 400, 500]

    for start, end in zip(
        boundaries[:-1],
        boundaries[1:],
    ):

        result, state = apply_policy_segment(
            p.iloc[:start],
            p.iloc[start:end],
            policy,
            state,
        )

        parts.append(result)

    combined = pd.concat(parts)

    pd.testing.assert_frame_equal(
        combined,
        expected,
    )


def test_policy_change_preserves_position():

    history = pd.Series(
        [0.70, 0.70, 0.70],
        index=[0, 1, 2],
    )

    p = pd.Series(
        [0.40, 0.40, 0.40],
        index=[3, 4, 5],
    )

    result, state = apply_policy_segment(
        history,
        p,
        SignalPolicy(min_holding_period=5),
        PortfolioState(1, 3),
    )

    assert result["position"].tolist() == [1, 1, 0]


def test_no_terminal_liquidation():

    p = pd.Series([0.70, 0.80])

    result, state = apply_policy_segment(
        empty_history(),
        p,
        SignalPolicy(),
    )

    assert result["position"].iloc[-1] == 1
    assert state.position == 1


def test_future_mutation():

    rng = np.random.default_rng(42)

    history = pd.Series(
        rng.random(100),
        index=range(100),
    )

    p = pd.Series(
        rng.random(200),
        index=range(100, 300),
    )

    policy = SignalPolicy(
        exit_threshold=0.45,
        entry_confirmation=3,
        min_holding_period=5,
    )

    original, _ = apply_policy_segment(
        history, p, policy
    )

    modified = p.copy()
    modified.iloc[100:] = 1.0

    result, _ = apply_policy_segment(
        history, modified, policy
    )

    pd.testing.assert_frame_equal(
        original.iloc[:100],
        result.iloc[:100],
    )


def test_inputs_not_modified():

    history = pd.Series(
        [0.40, 0.70],
        index=[0, 1],
    )

    p = pd.Series(
        [0.70, 0.40],
        index=[2, 3],
    )

    original_history = history.copy()
    original_p = p.copy()

    apply_policy_segment(
        history,
        p,
        SignalPolicy(),
    )

    pd.testing.assert_series_equal(
        history, original_history
    )

    pd.testing.assert_series_equal(
        p, original_p
    )


def test_overlapping_history():

    history = pd.Series(
        [0.40, 0.70],
        index=[0, 1],
    )

    p = pd.Series(
        [0.70, 0.40],
        index=[1, 2],
    )

    with pytest.raises(ValueError):
        apply_policy_segment(
            history, p, SignalPolicy()
        )


def test_empty_segment():

    with pytest.raises(ValueError):
        apply_policy_segment(
            empty_history(),
            empty_history(),
            SignalPolicy(),
        )


@pytest.mark.parametrize(
    "index",
    [[1, 1], [2, 1]],
)
def test_invalid_history_index(index):

    history = pd.Series(
        [0.40, 0.70],
        index=index,
    )

    p = pd.Series(
        [0.70, 0.40],
        index=[3, 4],
    )

    with pytest.raises(ValueError):
        apply_policy_segment(
            history, p, SignalPolicy()
        )


@pytest.mark.parametrize(
    "index",
    [[1, 1], [2, 1]],
)
def test_invalid_segment_index(index):

    p = pd.Series(
        [0.40, 0.70],
        index=index,
    )

    with pytest.raises(ValueError):
        apply_policy_segment(
            empty_history(),
            p,
            SignalPolicy(),
        )


def test_invalid_state_type():

    with pytest.raises(TypeError):
        apply_policy_segment(
            empty_history(),
            pd.Series([0.70]),
            SignalPolicy(),
            state={},
        )


def test_invalid_policy_type():

    with pytest.raises(TypeError):
        apply_policy_segment(
            empty_history(),
            pd.Series([0.70]),
            policy={},
        )


def test_invalid_history_probability():

    history = pd.Series(
        [0.40, np.nan],
        index=[0, 1],
    )

    p = pd.Series(
        [0.70],
        index=[2],
    )

    with pytest.raises(ValueError):
        apply_policy_segment(
            history, p, SignalPolicy()
        )


def test_invalid_segment_probability():

    with pytest.raises(ValueError):
        apply_policy_segment(
            empty_history(),
            pd.Series([0.70, np.inf]),
            SignalPolicy(),
        )


def test_continuous_economic_equivalence():

    from atr_quant_ml.backtesting.policy import (
        backtest_positions,
    )

    rng = np.random.default_rng(42)

    p = pd.Series(rng.random(1000))

    returns = pd.Series(
        rng.normal(0.0003, 0.01, 1000)
    )

    policy = SignalPolicy(
        exit_threshold=0.45,
        entry_confirmation=2,
        exit_confirmation=2,
        min_holding_period=5,
    )

    full = apply_signal_policy(p, policy)

    reference, reference_metrics = backtest_positions(
        returns,
        full["position"],
    )

    state = PortfolioState()
    parts = []

    boundaries = [0, 200, 400, 600, 800, 1000]

    for start, end in zip(
        boundaries[:-1],
        boundaries[1:],
    ):

        segment, state = apply_policy_segment(
            p.iloc[:start],
            p.iloc[start:end],
            policy,
            state,
        )

        parts.append(segment)

    combined = pd.concat(parts)

    result, metrics = backtest_positions(
        returns,
        combined["position"],
    )

    pd.testing.assert_frame_equal(
        reference,
        result,
    )

    for key in [
        "turnover",
        "final_equity",
        "cagr",
        "sharpe",
        "max_drawdown",
        "market_exposure",
    ]:

        assert metrics[key] == reference_metrics[key]


def test_policy_transition_cost():

    from atr_quant_ml.backtesting.policy import (
        backtest_positions,
    )

    p = pd.Series([0.70, 0.70, 0.40, 0.40])

    first, state = apply_policy_segment(
        p.iloc[:0],
        p.iloc[:2],
        SignalPolicy(),
    )

    second, state = apply_policy_segment(
        p.iloc[:2],
        p.iloc[2:],
        SignalPolicy(min_holding_period=3),
        state,
    )

    combined = pd.concat([first, second])

    assert combined["position"].tolist() == [
        1, 1, 1, 0
    ]

    result, metrics = backtest_positions(
        pd.Series([0.0] * 4),
        combined["position"],
    )

    assert metrics["turnover"] == 2

    np.testing.assert_allclose(
        result["cost"],
        [0.0007, 0.0, 0.0, 0.0007],
    )

    assert metrics["final_equity"] == pytest.approx(
        100000 * (1 - 0.0007) ** 2
    )
