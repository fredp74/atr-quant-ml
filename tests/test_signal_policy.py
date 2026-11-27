"""Integration tests for unified signal policies."""

from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.signals import (
    SignalPolicy,
    apply_signal_policy,
    hysteresis_signals,
    persistence_signals,
    minimum_holding_signals,
)


def test_default_configuration():
    policy = SignalPolicy()

    assert policy.entry_threshold == 0.60
    assert policy.exit_threshold is None
    assert policy.entry_confirmation == 1
    assert policy.exit_confirmation == 1
    assert policy.min_holding_period == 1


def test_immutable_configuration():
    policy = SignalPolicy()

    with pytest.raises(FrozenInstanceError):
        policy.entry_threshold = 0.70


def test_baseline_equivalence():
    rng = np.random.default_rng(42)
    p = pd.Series(rng.random(1000))

    result = apply_signal_policy(p)

    expected = (p >= 0.60).astype(int)

    np.testing.assert_array_equal(
        result["position"], expected
    )


def test_threshold_boundary():
    p = pd.Series([0.5999, 0.60, 0.6001, 0.59])

    result = apply_signal_policy(p)

    assert result["position"].tolist() == [0, 1, 1, 0]


def test_hysteresis_only():
    p = pd.Series([0.40, 0.65, 0.55, 0.40])

    result = apply_signal_policy(
        p, SignalPolicy(exit_threshold=0.45)
    )

    expected = hysteresis_signals(p)

    np.testing.assert_array_equal(
        result["position"], expected
    )


def test_persistence_only():
    p = pd.Series([0.40, 0.65, 0.66, 0.40])

    result = apply_signal_policy(
        p, SignalPolicy(entry_confirmation=2)
    )

    assert result["position"].tolist() == [0, 0, 1, 0]


def test_holding_only():
    p = pd.Series([0.65, 0.40, 0.40, 0.40])

    result = apply_signal_policy(
        p, SignalPolicy(min_holding_period=3)
    )

    assert result["position"].tolist() == [1, 1, 1, 0]


def test_combined_policy():
    p = pd.Series([
        0.40, 0.65, 0.62, 0.55,
        0.40, 0.39, 0.38, 0.37,
    ])

    policy = SignalPolicy(
        exit_threshold=0.45,
        entry_confirmation=2,
        min_holding_period=4,
    )

    result = apply_signal_policy(p, policy)

    assert result["position"].tolist() == [
        0, 0, 1, 1, 1, 1, 0, 0
    ]


def test_pipeline_equivalence():
    rng = np.random.default_rng(42)
    p = pd.Series(rng.random(1000))

    policy = SignalPolicy(
        exit_threshold=0.45,
        entry_confirmation=3,
        exit_confirmation=2,
        min_holding_period=5,
    )

    raw = hysteresis_signals(p)

    confirmed = persistence_signals(
        raw,
        entry_confirmation=3,
        exit_confirmation=2,
    )

    expected = minimum_holding_signals(
        confirmed, min_holding_period=5
    )

    result = apply_signal_policy(p, policy)

    np.testing.assert_array_equal(
        result["position"], expected
    )


def test_output_schema():
    p = pd.Series([0.40, 0.70])

    result = apply_signal_policy(p)

    assert list(result.columns) == [
        "probability",
        "raw_signal",
        "confirmed_signal",
        "position",
    ]


def test_index_preserved():
    index = pd.date_range("2020-01-01", periods=4)
    p = pd.Series([0.40, 0.70, 0.50, 0.30], index=index)

    result = apply_signal_policy(p)

    assert result.index.equals(index)


def test_input_not_modified():
    p = pd.Series([0.40, 0.70, 0.50])
    original = p.copy(deep=True)

    apply_signal_policy(p)

    pd.testing.assert_series_equal(p, original)


def test_no_execution_shift():
    p = pd.Series([0.70, 0.40])

    result = apply_signal_policy(p)

    assert result["position"].tolist() == [1, 0]


def test_no_terminal_liquidation():
    p = pd.Series([0.40, 0.70])

    result = apply_signal_policy(p)

    assert result["position"].iloc[-1] == 1


def test_prefix_causality():
    rng = np.random.default_rng(42)
    p = pd.Series(rng.random(500))

    policy = SignalPolicy(
        exit_threshold=0.45,
        entry_confirmation=3,
        exit_confirmation=2,
        min_holding_period=5,
    )

    full = apply_signal_policy(p, policy)

    for end in [1, 10, 50, 100, 250, 499]:

        prefix = apply_signal_policy(
            p.iloc[:end], policy
        )

        pd.testing.assert_frame_equal(
            prefix, full.iloc[:end]
        )


def test_future_mutation():
    rng = np.random.default_rng(42)
    p = pd.Series(rng.random(200))

    policy = SignalPolicy(
        exit_threshold=0.45,
        entry_confirmation=3,
        min_holding_period=5,
    )

    original = apply_signal_policy(p, policy)

    modified = p.copy()
    modified.iloc[100:] = 1.0

    result = apply_signal_policy(modified, policy)

    pd.testing.assert_frame_equal(
        original.iloc[:100],
        result.iloc[:100],
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"entry_threshold": -0.1},
        {"entry_threshold": 1.1},
        {"entry_threshold": np.nan},
        {"exit_threshold": 0.60},
        {"exit_threshold": 0.70},
        {"exit_threshold": -0.1},
        {"exit_threshold": np.nan},
        {"entry_confirmation": 0},
        {"exit_confirmation": 0},
        {"min_holding_period": 0},
        {"entry_confirmation": True},
        {"exit_confirmation": 1.5},
        {"min_holding_period": -1},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        SignalPolicy(**kwargs)


@pytest.mark.parametrize(
    "value", [np.nan, np.inf, -np.inf, -0.1, 1.1]
)
def test_invalid_probabilities(value):
    with pytest.raises(ValueError):
        apply_signal_policy(pd.Series([0.50, value]))


def test_empty_input():
    with pytest.raises(ValueError):
        apply_signal_policy(pd.Series(dtype=float))


def test_invalid_input_type():
    with pytest.raises(TypeError):
        apply_signal_policy([0.50, 0.60])


def test_invalid_policy_type():
    with pytest.raises(TypeError):
        apply_signal_policy(pd.Series([0.50]), {})


def test_duplicate_timestamps():
    p = pd.Series([0.50, 0.60], index=[1, 1])

    with pytest.raises(ValueError):
        apply_signal_policy(p)


def test_unsorted_timestamps():
    p = pd.Series([0.50, 0.60], index=[2, 1])

    with pytest.raises(ValueError):
        apply_signal_policy(p)
