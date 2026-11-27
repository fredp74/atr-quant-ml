"""Tests for causal signal persistence."""

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.signals import (
    hysteresis_signals,
    persistence_signals,
)


def test_entry_confirmation():
    s = pd.Series([0, 1, 1, 1, 1])

    assert persistence_signals(s).tolist() == [
        0, 0, 0, 1, 1
    ]


def test_immediate_exit():
    s = pd.Series([1, 1, 1, 0])

    assert persistence_signals(s).tolist() == [
        0, 0, 1, 0
    ]


def test_exit_confirmation():
    s = pd.Series([1, 0, 0, 0])

    result = persistence_signals(
        s,
        exit_confirmation=3,
        initial_position=1,
    )

    assert result.tolist() == [1, 1, 1, 0]


def test_interrupted_entry():
    s = pd.Series([1, 1, 0, 1, 1, 0])

    assert persistence_signals(s).sum() == 0


def test_interrupted_exit():
    s = pd.Series([0, 0, 1, 0, 0, 1])

    result = persistence_signals(
        s,
        exit_confirmation=3,
        initial_position=1,
    )

    assert result.sum() == len(s)


def test_asymmetric_confirmation():
    s = pd.Series([1, 1, 0, 1, 1, 1, 0, 0])

    result = persistence_signals(
        s,
        entry_confirmation=2,
        exit_confirmation=2,
    )

    assert result.tolist() == [
        0, 1, 1, 1, 1, 1, 1, 0
    ]


def test_identity_policy():
    s = pd.Series([0, 1, 0, 1, 1, 0])

    result = persistence_signals(
        s,
        entry_confirmation=1,
        exit_confirmation=1,
    )

    assert result.tolist() == s.tolist()


def test_all_cash():
    s = pd.Series([0] * 100)

    assert persistence_signals(s).sum() == 0


def test_all_long():
    s = pd.Series([1] * 100)

    assert persistence_signals(s).sum() == 98


def test_no_terminal_liquidation():
    s = pd.Series([1, 1, 1, 1])

    assert persistence_signals(s).iloc[-1] == 1


def test_index_preserved():
    index = pd.date_range("2020-01-01", periods=5)
    s = pd.Series([0, 1, 1, 1, 0], index=index)

    result = persistence_signals(s)

    assert result.index.equals(index)
    assert result.name == "signal"


def test_input_not_modified():
    s = pd.Series([0, 1, 1, 1])
    original = s.copy(deep=True)

    persistence_signals(s)

    pd.testing.assert_series_equal(s, original)


def test_prefix_causality():
    rng = np.random.default_rng(42)
    s = pd.Series(rng.integers(0, 2, 500))

    full = persistence_signals(
        s, entry_confirmation=3, exit_confirmation=2
    )

    for end in [1, 10, 50, 100, 250, 499]:
        prefix = persistence_signals(
            s.iloc[:end],
            entry_confirmation=3,
            exit_confirmation=2,
        )

        np.testing.assert_array_equal(
            prefix.to_numpy(),
            full.iloc[:end].to_numpy(),
        )


def test_future_mutation():
    rng = np.random.default_rng(42)
    s = pd.Series(rng.integers(0, 2, 200))

    original = persistence_signals(s)

    modified = s.copy()
    modified.iloc[100:] = 1

    result = persistence_signals(modified)

    np.testing.assert_array_equal(
        original.iloc[:100],
        result.iloc[:100],
    )


def test_chunk_continuity():
    s = pd.Series([0, 1, 1, 1, 0, 0, 1, 1, 1])

    full = persistence_signals(
        s, entry_confirmation=3, exit_confirmation=2
    )

    first = persistence_signals(
        s.iloc[:3],
        entry_confirmation=3,
        exit_confirmation=2,
    )

    assert first.attrs["final_pending_count"] == 2

    second = persistence_signals(
        s.iloc[3:],
        entry_confirmation=3,
        exit_confirmation=2,
        initial_position=first.attrs["final_position"],
        initial_pending_count=first.attrs[
            "final_pending_count"
        ],
    )

    np.testing.assert_array_equal(
        pd.concat([first, second]).to_numpy(),
        full.to_numpy(),
    )


def test_hysteresis_integration():
    p = pd.Series([0.40, 0.65, 0.55, 0.52, 0.40])

    raw = hysteresis_signals(p)

    result = persistence_signals(
        raw,
        entry_confirmation=2,
        exit_confirmation=1,
    )

    assert result.tolist() == [0, 0, 1, 1, 0]


def test_empty_input():
    with pytest.raises(ValueError):
        persistence_signals(pd.Series(dtype=float))


def test_invalid_input_type():
    with pytest.raises(TypeError):
        persistence_signals([0, 1])


@pytest.mark.parametrize(
    "value", [0, -1, 1.5, True, np.nan]
)
def test_invalid_entry_confirmation(value):
    with pytest.raises(ValueError):
        persistence_signals(
            pd.Series([0, 1]),
            entry_confirmation=value,
        )


@pytest.mark.parametrize(
    "value", [0, -1, 1.5, True, np.nan]
)
def test_invalid_exit_confirmation(value):
    with pytest.raises(ValueError):
        persistence_signals(
            pd.Series([0, 1]),
            exit_confirmation=value,
        )


@pytest.mark.parametrize(
    "value", [np.nan, np.inf, -np.inf, -1, 2, 0.5]
)
def test_invalid_signal(value):
    with pytest.raises(ValueError):
        persistence_signals(pd.Series([0, value]))


@pytest.mark.parametrize("value", [-1, 2, 0.5])
def test_invalid_initial_position(value):
    with pytest.raises(ValueError):
        persistence_signals(
            pd.Series([0, 1]),
            initial_position=value,
        )


@pytest.mark.parametrize("value", [-1, 3, 1.5, True])
def test_invalid_pending_count(value):
    with pytest.raises(ValueError):
        persistence_signals(
            pd.Series([0, 1]),
            initial_pending_count=value,
        )


def test_duplicate_timestamps():
    s = pd.Series([0, 1], index=[1, 1])

    with pytest.raises(ValueError):
        persistence_signals(s)


def test_unsorted_timestamps():
    s = pd.Series([0, 1], index=[2, 1])

    with pytest.raises(ValueError):
        persistence_signals(s)
