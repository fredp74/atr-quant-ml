"""Tests for causal minimum holding periods."""

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.signals import (
    hysteresis_signals,
    persistence_signals,
    minimum_holding_signals,
)


def test_minimum_holding_period():
    s = pd.Series([1, 0, 0, 0, 0, 0])

    result = minimum_holding_signals(s)

    assert result.tolist() == [1, 1, 1, 1, 1, 0]


def test_identity_policy():
    s = pd.Series([0, 1, 0, 1, 1, 0])

    result = minimum_holding_signals(
        s, min_holding_period=1
    )

    assert result.tolist() == s.tolist()


def test_delayed_entry():
    s = pd.Series([0, 0, 1, 0, 0, 0])

    result = minimum_holding_signals(
        s, min_holding_period=3
    )

    assert result.tolist() == [0, 0, 1, 1, 1, 0]


def test_exit_after_minimum():
    s = pd.Series([1, 1, 1, 1, 0])

    result = minimum_holding_signals(
        s, min_holding_period=3
    )

    assert result.tolist() == [1, 1, 1, 1, 0]


def test_blocked_exit_not_queued():
    s = pd.Series([1, 0, 0, 1, 1, 0])

    result = minimum_holding_signals(
        s, min_holding_period=3
    )

    assert result.tolist() == [1, 1, 1, 1, 1, 0]


def test_multiple_holding_cycles():
    s = pd.Series([1, 0, 0, 1, 0, 0])

    result = minimum_holding_signals(
        s, min_holding_period=2
    )

    assert result.tolist() == [1, 1, 0, 1, 1, 0]


def test_all_cash():
    s = pd.Series([0] * 100)

    result = minimum_holding_signals(s)

    assert result.sum() == 0
    assert result.attrs["final_holding_age"] == 0


def test_all_long():
    s = pd.Series([1] * 100)

    result = minimum_holding_signals(s)

    assert result.sum() == 100
    assert result.attrs["final_holding_age"] == 100


def test_no_terminal_liquidation():
    s = pd.Series([1, 0])

    result = minimum_holding_signals(s)

    assert result.iloc[-1] == 1


def test_initial_long_position():
    s = pd.Series([0, 0, 0])

    result = minimum_holding_signals(
        s,
        min_holding_period=5,
        initial_position=1,
        initial_holding_age=3,
    )

    assert result.tolist() == [1, 1, 0]


def test_initial_long_exit_allowed():
    s = pd.Series([0])

    result = minimum_holding_signals(
        s,
        initial_position=1,
        initial_holding_age=5,
    )

    assert result.tolist() == [0]


def test_index_preserved():
    index = pd.date_range("2020-01-01", periods=4)
    s = pd.Series([0, 1, 0, 0], index=index)

    result = minimum_holding_signals(s)

    assert result.index.equals(index)
    assert result.name == "signal"


def test_input_not_modified():
    s = pd.Series([0, 1, 0, 1])
    original = s.copy(deep=True)

    minimum_holding_signals(s)

    pd.testing.assert_series_equal(s, original)


def test_prefix_causality():
    rng = np.random.default_rng(42)
    s = pd.Series(rng.integers(0, 2, 500))

    full = minimum_holding_signals(s)

    for end in [1, 10, 50, 100, 250, 499]:

        prefix = minimum_holding_signals(s.iloc[:end])

        np.testing.assert_array_equal(
            prefix.to_numpy(),
            full.iloc[:end].to_numpy(),
        )


def test_future_mutation():
    rng = np.random.default_rng(42)
    s = pd.Series(rng.integers(0, 2, 200))

    original = minimum_holding_signals(s)

    modified = s.copy()
    modified.iloc[100:] = 1

    result = minimum_holding_signals(modified)

    np.testing.assert_array_equal(
        original.iloc[:100],
        result.iloc[:100],
    )


def test_chunk_continuity():
    s = pd.Series([1, 0, 0, 0, 0, 0, 1, 0])

    full = minimum_holding_signals(s)

    first = minimum_holding_signals(s.iloc[:3])

    second = minimum_holding_signals(
        s.iloc[3:],
        initial_position=first.attrs["final_position"],
        initial_holding_age=first.attrs[
            "final_holding_age"
        ],
    )

    np.testing.assert_array_equal(
        pd.concat([first, second]).to_numpy(),
        full.to_numpy(),
    )

    assert second.attrs == full.attrs


def test_full_signal_pipeline():
    p = pd.Series([
        0.40, 0.65, 0.62, 0.55,
        0.40, 0.39, 0.38, 0.37,
    ])

    raw = hysteresis_signals(p)

    confirmed = persistence_signals(
        raw,
        entry_confirmation=2,
        exit_confirmation=1,
    )

    result = minimum_holding_signals(
        confirmed,
        min_holding_period=4,
    )

    assert result.tolist() == [
        0, 0, 1, 1, 1, 1, 0, 0
    ]


def test_empty_input():
    with pytest.raises(ValueError):
        minimum_holding_signals(pd.Series(dtype=float))


def test_invalid_input_type():
    with pytest.raises(TypeError):
        minimum_holding_signals([0, 1])


@pytest.mark.parametrize(
    "value", [0, -1, 1.5, True, np.nan]
)
def test_invalid_holding_period(value):
    with pytest.raises(ValueError):
        minimum_holding_signals(
            pd.Series([0, 1]),
            min_holding_period=value,
        )


@pytest.mark.parametrize(
    "value", [np.nan, np.inf, -np.inf, -1, 2, 0.5]
)
def test_invalid_signal(value):
    with pytest.raises(ValueError):
        minimum_holding_signals(pd.Series([0, value]))


@pytest.mark.parametrize("value", [-1, 2, 0.5])
def test_invalid_initial_position(value):
    with pytest.raises(ValueError):
        minimum_holding_signals(
            pd.Series([0, 1]),
            initial_position=value,
        )


@pytest.mark.parametrize("value", [-1, 1.5, True, np.nan])
def test_invalid_holding_age(value):
    with pytest.raises(ValueError):
        minimum_holding_signals(
            pd.Series([0, 1]),
            initial_holding_age=value,
        )


@pytest.mark.parametrize(
    "position,age", [(0, 1), (1, 0)]
)
def test_inconsistent_initial_state(position, age):
    with pytest.raises(ValueError):
        minimum_holding_signals(
            pd.Series([0, 1]),
            initial_position=position,
            initial_holding_age=age,
        )


def test_duplicate_timestamps():
    s = pd.Series([0, 1], index=[1, 1])

    with pytest.raises(ValueError):
        minimum_holding_signals(s)


def test_unsorted_timestamps():
    s = pd.Series([0, 1], index=[2, 1])

    with pytest.raises(ValueError):
        minimum_holding_signals(s)
