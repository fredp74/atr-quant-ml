"""Tests for causal signal hysteresis."""

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.signals import hysteresis_signals


def test_basic_hysteresis():
    p = pd.Series([0.40, 0.60, 0.55, 0.46, 0.45, 0.50])
    result = hysteresis_signals(p)

    assert result.tolist() == [0, 1, 1, 1, 0, 0]


def test_entry_boundary():
    p = pd.Series([0.5999, 0.60])

    assert hysteresis_signals(p).tolist() == [0, 1]


def test_exit_boundary():
    p = pd.Series([0.60, 0.4501, 0.45])

    assert hysteresis_signals(p).tolist() == [1, 1, 0]


def test_neutral_zone_from_cash():
    p = pd.Series([0.50, 0.55, 0.59])

    assert hysteresis_signals(p).tolist() == [0, 0, 0]


def test_neutral_zone_from_long():
    p = pd.Series([0.50, 0.55, 0.59])

    result = hysteresis_signals(p, initial_position=1)

    assert result.tolist() == [1, 1, 1]


def test_repeated_entries_and_exits():
    p = pd.Series([0.70, 0.30, 0.80, 0.20])

    assert hysteresis_signals(p).tolist() == [1, 0, 1, 0]


def test_all_cash():
    p = pd.Series([0.10] * 100)

    assert hysteresis_signals(p).sum() == 0


def test_all_long():
    p = pd.Series([0.90] * 100)

    assert hysteresis_signals(p).sum() == 100


def test_custom_thresholds():
    p = pd.Series([0.64, 0.65, 0.51, 0.50])

    result = hysteresis_signals(
        p,
        entry_threshold=0.65,
        exit_threshold=0.50,
    )

    assert result.tolist() == [0, 1, 1, 0]


def test_index_preserved():
    index = pd.date_range("2020-01-01", periods=4)
    p = pd.Series([0.30, 0.70, 0.50, 0.20], index=index)

    result = hysteresis_signals(p)

    assert result.index.equals(index)
    assert result.name == "signal"


def test_output_binary():
    rng = np.random.default_rng(42)
    p = pd.Series(rng.random(1000))

    result = hysteresis_signals(p)

    assert set(result.unique()) <= {0, 1}


def test_no_terminal_liquidation():
    p = pd.Series([0.30, 0.70, 0.80])

    assert hysteresis_signals(p).iloc[-1] == 1


def test_input_not_modified():
    p = pd.Series([0.30, 0.70, 0.50])
    original = p.copy(deep=True)

    hysteresis_signals(p)

    pd.testing.assert_series_equal(p, original)


def test_prefix_causality():
    rng = np.random.default_rng(42)
    p = pd.Series(rng.random(500))

    full = hysteresis_signals(p)

    for end in [1, 10, 50, 100, 250, 499]:
        prefix = hysteresis_signals(p.iloc[:end])

        pd.testing.assert_series_equal(
            prefix,
            full.iloc[:end],
        )


def test_future_mutation_does_not_change_past():
    rng = np.random.default_rng(42)
    p = pd.Series(rng.random(200))

    original = hysteresis_signals(p)

    modified = p.copy()
    modified.iloc[100:] = 1.0

    result = hysteresis_signals(modified)

    pd.testing.assert_series_equal(
        original.iloc[:100],
        result.iloc[:100],
    )


def test_chunk_continuity():
    rng = np.random.default_rng(42)
    p = pd.Series(rng.random(500))

    full = hysteresis_signals(p)

    first = hysteresis_signals(p.iloc[:250])

    second = hysteresis_signals(
        p.iloc[250:],
        initial_position=int(first.iloc[-1]),
    )

    combined = pd.concat([first, second])

    pd.testing.assert_series_equal(full, combined)


def test_empty_input():
    with pytest.raises(ValueError):
        hysteresis_signals(pd.Series(dtype=float))


def test_invalid_input_type():
    with pytest.raises(TypeError):
        hysteresis_signals([0.5, 0.6])


@pytest.mark.parametrize(
    "entry,exit",
    [
        (0.40, 0.60),
        (0.60, 0.60),
        (1.10, 0.40),
        (0.60, -0.10),
        (np.nan, 0.40),
        (0.60, np.inf),
    ],
)
def test_invalid_thresholds(entry, exit):
    with pytest.raises(ValueError):
        hysteresis_signals(
            pd.Series([0.50]),
            entry_threshold=entry,
            exit_threshold=exit,
        )


@pytest.mark.parametrize("value", [-1, 2, 0.5])
def test_invalid_initial_position(value):
    with pytest.raises(ValueError):
        hysteresis_signals(
            pd.Series([0.50]),
            initial_position=value,
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf, -0.1, 1.1],
)
def test_invalid_probability(value):
    with pytest.raises(ValueError):
        hysteresis_signals(pd.Series([0.50, value]))


def test_duplicate_timestamps():
    p = pd.Series([0.50, 0.60], index=[1, 1])

    with pytest.raises(ValueError):
        hysteresis_signals(p)


def test_unsorted_timestamps():
    p = pd.Series([0.50, 0.60], index=[2, 1])

    with pytest.raises(ValueError):
        hysteresis_signals(p)
