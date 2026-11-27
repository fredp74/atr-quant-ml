"""Tests for deterministic policy optimization."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from atr_quant_ml.signals import SignalPolicy

from atr_quant_ml.backtesting.optimization import (
    generate_policy_grid,
    candidate_is_eligible,
    select_policy,
)


@pytest.fixture
def config():
    path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "signal_optimization_exp004.yaml"
    )

    return yaml.safe_load(
        path.read_text(encoding="utf-8")
    )


@pytest.fixture
def baseline():
    return {
        "sharpe": 0.45,
        "cagr": 0.04,
        "max_drawdown": -0.25,
        "turnover": 100.0,
        "market_exposure": 0.42,
    }


@pytest.fixture
def candidate():
    return {
        "sharpe": 0.65,
        "cagr": 0.06,
        "max_drawdown": -0.20,
        "turnover": 40.0,
        "market_exposure": 0.45,
    }


def test_grid_size(config):
    policies = generate_policy_grid(config["grid"])

    assert len(policies) == 384


def test_grid_unique(config):
    policies = generate_policy_grid(config["grid"])

    assert len(set(policies)) == 384


def test_grid_deterministic(config):
    first = generate_policy_grid(config["grid"])
    second = generate_policy_grid(config["grid"])

    assert first == second


def test_grid_contains_baseline(config):
    policies = generate_policy_grid(config["grid"])

    assert SignalPolicy() in policies


def test_invalid_grid(config):
    grid = dict(config["grid"])
    del grid["entry_threshold"]

    with pytest.raises(ValueError):
        generate_policy_grid(grid)


def test_empty_grid_parameter(config):
    grid = dict(config["grid"])
    grid["entry_threshold"] = []

    with pytest.raises(ValueError):
        generate_policy_grid(grid)


def test_duplicate_grid_parameter(config):
    grid = dict(config["grid"])
    grid["entry_threshold"] = [0.60, 0.60]

    with pytest.raises(ValueError):
        generate_policy_grid(grid)


def test_eligible_candidate(candidate, baseline):
    assert candidate_is_eligible(candidate, baseline)


def test_turnover_boundary(candidate, baseline):
    candidate["turnover"] = 50

    assert candidate_is_eligible(candidate, baseline)


def test_drawdown_boundary(candidate, baseline):
    candidate["max_drawdown"] = -0.25

    assert candidate_is_eligible(candidate, baseline)


@pytest.mark.parametrize(
    "key,value",
    [
        ("turnover", 51),
        ("cagr", 0.04),
        ("cagr", 0.03),
        ("max_drawdown", -0.26),
        ("market_exposure", 0.09),
        ("market_exposure", 0.91),
        ("sharpe", np.nan),
        ("cagr", np.inf),
    ],
)
def test_ineligible_candidate(
    candidate, baseline, key, value
):
    candidate[key] = value

    assert not candidate_is_eligible(
        candidate, baseline
    )


def test_fallback_to_baseline():
    p = pd.Series([0.40, 0.70] * 100)
    r = pd.Series([0.01, 0.02] * 100)

    selected, results, diagnostics = select_policy(
        p, r, [SignalPolicy()]
    )

    assert selected == SignalPolicy()
    assert diagnostics["fallback"]
    assert diagnostics["eligible_count"] == 0
    assert not results["selected"].any()


def test_selection_deterministic():
    rng = np.random.default_rng(42)

    p = pd.Series(rng.random(200))
    r = pd.Series(rng.normal(0.001, 0.01, 200))

    policies = [
        SignalPolicy(),
        SignalPolicy(exit_threshold=0.45),
        SignalPolicy(entry_confirmation=3),
        SignalPolicy(min_holding_period=5),
    ]

    first = select_policy(p, r, policies)
    second = select_policy(p, r, policies)

    assert first[0] == second[0]

    pd.testing.assert_frame_equal(
        first[1], second[1]
    )


def test_all_candidates_recorded():
    p = pd.Series([0.40, 0.70] * 100)
    r = pd.Series([0.01, 0.02] * 100)

    policies = [
        SignalPolicy(),
        SignalPolicy(entry_confirmation=2),
        SignalPolicy(min_holding_period=5),
    ]

    _, results, diagnostics = select_policy(
        p, r, policies
    )

    assert len(results) == 3
    assert diagnostics["candidate_count"] == 3
    assert results["candidate_id"].is_unique


def test_empty_candidates():
    with pytest.raises(ValueError):
        select_policy(
            pd.Series([0.60]),
            pd.Series([0.01]),
            [],
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"maximum_turnover_ratio": -0.1},
        {"maximum_turnover_ratio": 1.1},
        {"minimum_exposure": -0.1},
        {"maximum_exposure": 1.1},
        {"minimum_exposure": 0.95},
    ],
)
def test_invalid_constraints(kwargs):
    with pytest.raises(ValueError):
        select_policy(
            pd.Series([0.40, 0.70]),
            pd.Series([0.01, 0.02]),
            [SignalPolicy()],
            **kwargs,
        )


def test_duplicate_candidates():
    with pytest.raises(ValueError):
        select_policy(
            pd.Series([0.40, 0.70]),
            pd.Series([0.01, 0.02]),
            [SignalPolicy(), SignalPolicy()],
        )


def test_candidate_ranking(monkeypatch):

    baseline_metrics = {
        "sharpe": 0.45,
        "cagr": 0.04,
        "max_drawdown": -0.25,
        "turnover": 100.0,
        "market_exposure": 0.42,
    }

    policies = [
        SignalPolicy(entry_confirmation=2),
        SignalPolicy(entry_confirmation=3),
        SignalPolicy(entry_confirmation=5),
    ]

    def fake_backtest(p, r, policy, **kwargs):

        metrics = baseline_metrics.copy()

        if policy.entry_confirmation != 1:
            metrics.update({
                "sharpe": 0.70,
                "cagr": 0.06,
                "max_drawdown": -0.20,
                "turnover": 40.0,
            })

        if policy.entry_confirmation == 3:
            metrics["cagr"] = 0.07

        if policy.entry_confirmation == 5:
            metrics["cagr"] = 0.07
            metrics["turnover"] = 30.0

        return pd.DataFrame(), metrics

    monkeypatch.setattr(
        "atr_quant_ml.backtesting.optimization."
        "run_policy_backtest",
        fake_backtest,
    )

    selected, results, diagnostics = select_policy(
        pd.Series([0.60, 0.70]),
        pd.Series([0.01, 0.02]),
        policies,
    )

    assert selected == policies[2]
    assert diagnostics["eligible_count"] == 3
    assert not diagnostics["fallback"]
    assert results["selected"].sum() == 1


@pytest.mark.parametrize(
    "value",
    [
        None,
        np.nan,
        np.inf,
        -np.inf,
        "undefined",
        "0.65",
        True,
    ],
)
def test_undefined_candidate_metric(
    candidate, baseline, value
):
    candidate["sharpe"] = value

    assert not candidate_is_eligible(
        candidate, baseline
    )


@pytest.mark.parametrize(
    "value",
    [None, np.nan, np.inf, -np.inf],
)
def test_undefined_baseline_metric(
    candidate, baseline, value
):
    baseline["sharpe"] = value

    assert not candidate_is_eligible(
        candidate, baseline
    )


def test_numpy_numeric_metrics(candidate, baseline):

    candidate["sharpe"] = np.float64(0.65)
    candidate["turnover"] = np.int64(40)

    assert candidate_is_eligible(
        candidate, baseline
    )


def test_cash_candidate_recorded_not_selected():

    p = pd.Series([0.40, 0.70] * 100)
    r = pd.Series([0.01, 0.02] * 100)

    policies = [
        SignalPolicy(),
        SignalPolicy(entry_confirmation=2),
    ]

    selected, results, diagnostics = select_policy(
        p, r, policies
    )

    cash = results.loc[
        results["candidate_id"] == 1
    ].iloc[0]

    assert cash["market_exposure"] == 0
    assert cash["turnover"] == 0
    assert not cash["eligible"]
    assert not cash["selected"]

    assert len(results) == 2
    assert diagnostics["candidate_count"] == 2
    assert diagnostics["fallback"]
    assert selected == SignalPolicy()
