"""Regression tests for conditional economic metrics."""

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.regimes.economic_data import (
    normalize_economic_daily,
)

from atr_quant_ml.regimes.economic import (
    conditional_performance,
    evaluate_economic_models,
    evaluate_economic_regimes,
)

from test_regime_economic_data import make_daily


@pytest.fixture
def daily():

    return normalize_economic_daily(
        make_daily(
            position=(1, 1, 1, 1),
            asset=(0.02, -0.01, 0.03, -0.02),
            cost_rate=0,
        ),
        cost_rate=0,
    )


def test_observation_counts(daily):

    result = conditional_performance(daily)

    assert result["observations"] == 4
    assert result["positive_days"] == 2
    assert result["negative_days"] == 2
    assert result["flat_days"] == 0
    assert result["invested_days"] == 4


def test_mean_return(daily):

    result = conditional_performance(daily)

    assert result["mean_daily_return"] == pytest.approx(
        0.005
    )

    assert result["median_daily_return"] == pytest.approx(
        0.005
    )


def test_annualized_mean(daily):

    result = conditional_performance(daily)

    assert result["conditional_annualized_mean"] == pytest.approx(
        0.005 * 252
    )


def test_population_volatility(daily):

    result = conditional_performance(daily)

    expected = np.std(
        [0.02, -0.01, 0.03, -0.02],
        ddof=0,
    )

    assert result["daily_volatility"] == pytest.approx(
        expected
    )

    assert result[
        "conditional_annualized_volatility"
    ] == pytest.approx(
        expected * np.sqrt(252)
    )


def test_sample_volatility(daily):

    result = conditional_performance(daily, ddof=1)

    assert result["daily_volatility"] == pytest.approx(
        np.std([0.02, -0.01, 0.03, -0.02], ddof=1)
    )


def test_sharpe(daily):

    result = conditional_performance(daily)

    expected = (
        0.005
        / np.std([0.02, -0.01, 0.03, -0.02])
        * np.sqrt(252)
    )

    assert result["conditional_sharpe"] == pytest.approx(
        expected
    )


def test_nonzero_risk_free_rate(daily):

    result = conditional_performance(
        daily,
        risk_free_rate=0.03,
    )

    daily_rf = 1.03 ** (1 / 252) - 1

    expected = (
        (0.005 - daily_rf)
        / np.std([0.02, -0.01, 0.03, -0.02])
        * np.sqrt(252)
    )

    assert result["conditional_sharpe"] == pytest.approx(
        expected
    )


def test_profit_factor(daily):

    result = conditional_performance(daily)

    assert result["profit_factor"] == pytest.approx(
        0.05 / 0.03
    )


def test_positive_and_negative_ratios(daily):

    result = conditional_performance(daily)

    assert result["positive_day_ratio"] == 0.5
    assert result["negative_day_ratio"] == 0.5


def test_best_worst_day(daily):

    result = conditional_performance(daily)

    assert result["best_day"] == pytest.approx(0.03)
    assert result["worst_day"] == pytest.approx(-0.02)


def test_exposure(daily):

    result = conditional_performance(daily)

    assert result["market_exposure"] == 1
    assert result["invested_day_ratio"] == 1


def test_empty_regime(daily):

    result = conditional_performance(daily.iloc[:0])

    assert result["observations"] == 0
    assert result["turnover"] == 0
    assert result["net_log_return"] == 0
    assert np.isnan(result["conditional_sharpe"])
    assert np.isnan(result["market_exposure"])
    assert np.isnan(result["mean_daily_return"])


def test_single_observation(daily):

    result = conditional_performance(daily.iloc[:1])

    assert result["observations"] == 1
    assert result["daily_volatility"] == 0
    assert np.isnan(result["conditional_sharpe"])


def test_single_observation_ddof_one(daily):

    result = conditional_performance(
        daily.iloc[:1],
        ddof=1,
    )

    assert np.isnan(result["daily_volatility"])
    assert np.isnan(result["conditional_sharpe"])


def test_all_cash():

    daily = normalize_economic_daily(
        make_daily(position=(0, 0, 0, 0))
    )

    result = conditional_performance(daily)

    assert result["flat_days"] == 4
    assert result["market_exposure"] == 0
    assert result["daily_volatility"] == 0
    assert np.isnan(result["conditional_sharpe"])
    assert np.isnan(result["profit_factor"])


def test_no_losses(daily):

    result = conditional_performance(
        daily.loc[daily["net_return"] > 0]
    )

    assert np.isnan(result["profit_factor"])


def test_no_gains(daily):

    result = conditional_performance(
        daily.loc[daily["net_return"] < 0]
    )

    assert result["profit_factor"] == 0


def test_log_return(daily):

    result = conditional_performance(daily)

    assert result["net_log_return"] == pytest.approx(
        np.log1p(daily["net_return"]).sum()
    )


def test_no_artificial_path_metrics(daily):

    result = conditional_performance(daily)

    assert "cagr" not in result
    assert "max_drawdown" not in result
    assert "final_equity" not in result


@pytest.mark.parametrize(
    "kwargs",
    [
        {"periods_per_year": 0},
        {"periods_per_year": -1},
        {"periods_per_year": 252.5},
        {"periods_per_year": True},
        {"risk_free_rate": -1},
        {"risk_free_rate": np.inf},
        {"risk_free_rate": np.nan},
        {"ddof": -1},
        {"ddof": 2},
        {"ddof": True},
    ],
)
def test_invalid_parameters(daily, kwargs):

    with pytest.raises(ValueError):
        conditional_performance(daily, **kwargs)


def test_invalid_accounting(daily):

    daily["net_log_return"] += 0.1

    with pytest.raises(ValueError):
        conditional_performance(daily)


def test_evaluate_models(daily):

    result = evaluate_economic_models(
        {"a": daily, "b": daily.copy()},
        models=("a", "b"),
    )

    assert len(result) == 2
    assert result["observations"].eq(4).all()


def test_model_calendar_mismatch(daily):

    with pytest.raises(ValueError):
        evaluate_economic_models(
            {"a": daily, "b": daily.iloc[1:]},
            models=("a", "b"),
        )


@pytest.fixture
def regimes(daily):

    return pd.Series(
        ["bull", "bear", "bull", "bull"],
        index=daily.index,
        name="trend_regime",
    )


def test_regime_coverage(daily, regimes):

    result = evaluate_economic_regimes(
        {"a": daily},
        regimes,
        ["bull", "bear", "sideways"],
        models=("a",),
        minimum_observations=2,
    ).set_index("regime")

    assert result.loc["bull", "observations"] == 3
    assert result.loc["bear", "observations"] == 1
    assert result.loc["sideways", "observations"] == 0

    assert result.loc["bull", "episodes"] == 2
    assert result.loc["bear", "episodes"] == 1
    assert result.loc["sideways", "episodes"] == 0

    assert bool(result.loc["bull", "minimum_sample_met"])
    assert not bool(result.loc["bear", "minimum_sample_met"])
    assert not bool(result.loc["sideways", "observed"])


def test_regime_calendar_mismatch(daily, regimes):

    with pytest.raises(ValueError):
        evaluate_economic_regimes(
            {"a": daily},
            regimes.iloc[1:],
            ["bull", "bear"],
            models=("a",),
        )


def test_unknown_regime(daily, regimes):

    with pytest.raises(ValueError):
        evaluate_economic_regimes(
            {"a": daily},
            regimes,
            ["bull"],
            models=("a",),
        )


def test_missing_regime(daily, regimes):

    regimes.iloc[0] = None

    with pytest.raises(ValueError):
        evaluate_economic_regimes(
            {"a": daily},
            regimes,
            ["bull", "bear"],
            models=("a",),
        )


def test_duplicate_regime_states(daily, regimes):

    with pytest.raises(ValueError):
        evaluate_economic_regimes(
            {"a": daily},
            regimes,
            ["bull", "bear", "bull"],
            models=("a",),
        )


def test_invalid_minimum_sample(daily, regimes):

    with pytest.raises(ValueError):
        evaluate_economic_regimes(
            {"a": daily},
            regimes,
            ["bull", "bear"],
            models=("a",),
            minimum_observations=0,
        )
