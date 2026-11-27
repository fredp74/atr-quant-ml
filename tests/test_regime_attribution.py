"""Regression tests for economic return and risk attribution."""

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.regimes.economic_data import (
    normalize_economic_daily,
)

from atr_quant_ml.regimes.attribution import (
    ADDITIVE_COLUMNS,
    attribute_economic_regimes,
    paired_log_attribution,
)

from test_regime_economic_data import make_daily


@pytest.fixture
def sample():

    asset = (0.00, 0.02, 0.04, 0.06)

    active = normalize_economic_daily(
        make_daily(
            position=(1, 1, 1, 1),
            asset=asset,
            cost_rate=0,
        ),
        cost_rate=0,
    )

    passive = normalize_economic_daily(
        make_daily(
            position=(0.5, 0.5, 0.5, 0.5),
            asset=asset,
            cost_rate=0,
        ),
        cost_rate=0,
    )

    regimes = pd.Series(
        ["a", "a", "b", "b"],
        index=active.index,
        name="test_regime",
    )

    return active, passive, regimes


def attribute(active, regimes):

    return attribute_economic_regimes(
        {"active": active},
        regimes,
        ["a", "b", "absent"],
        models=("active",),
        minimum_observations=2,
    )


def test_observation_weights(sample):

    active, _, regimes = sample

    result = attribute(active, regimes)

    np.testing.assert_allclose(
        result["observation_weight"],
        [0.5, 0.5, 0],
    )


def test_arithmetic_return_attribution(sample):

    active, _, regimes = sample

    result = attribute(active, regimes)

    np.testing.assert_allclose(
        result["arithmetic_return_contribution"],
        [0.005, 0.025, 0],
        atol=1e-12,
    )


def test_exposure_attribution(sample):

    active, _, regimes = sample

    result = attribute(active, regimes)

    np.testing.assert_allclose(
        result["exposure_contribution"],
        [0.5, 0.5, 0],
    )


def test_within_regime_variance(sample):

    active, _, regimes = sample

    result = attribute(active, regimes)

    np.testing.assert_allclose(
        result["within_regime_variance"],
        [0.00005, 0.00005, 0],
        atol=1e-12,
    )


def test_between_regime_variance(sample):

    active, _, regimes = sample

    result = attribute(active, regimes)

    np.testing.assert_allclose(
        result["between_regime_variance"],
        [0.0002, 0.0002, 0],
        atol=1e-12,
    )


def test_total_variance(sample):

    active, _, regimes = sample

    result = attribute(active, regimes)

    assert result[
        "total_variance_contribution"
    ].sum() == pytest.approx(0.0005)


def test_annualized_variance(sample):

    active, _, regimes = sample

    result = attribute(active, regimes)

    assert result[
        "annualized_variance_contribution"
    ].sum() == pytest.approx(0.0005 * 252)


def test_variance_shares(sample):

    active, _, regimes = sample

    result = attribute(active, regimes)

    np.testing.assert_allclose(
        result["variance_share"],
        [0.5, 0.5, 0],
        atol=1e-12,
    )


def test_log_growth_attribution(sample):

    active, _, regimes = sample

    result = attribute(active, regimes)

    expected = np.log1p(active["net_return"]).sum()

    assert result[
        "log_growth_contribution"
    ].sum() == pytest.approx(expected)


def test_absent_regime(sample):

    active, _, regimes = sample

    result = attribute(active, regimes)

    absent = result.loc[
        result["regime"].eq("absent")
    ].iloc[0]

    for column in ADDITIVE_COLUMNS:
        assert absent[column] == 0

    assert absent["variance_share"] == 0
    assert np.isnan(absent["conditional_sharpe"])


def test_zero_global_variance(sample):

    _, _, regimes = sample

    cash = normalize_economic_daily(
        make_daily(position=(0, 0, 0, 0))
    )

    result = attribute(cash, regimes)

    assert result["variance_share"].isna().all()

    assert result[
        "total_variance_contribution"
    ].eq(0).all()


def test_terminal_cost_assigned_once(sample):

    _, _, regimes = sample

    active = normalize_economic_daily(
        make_daily(position=(1, 1, 1, 1))
    )

    result = attribute(active, regimes).set_index("regime")

    assert result.loc["a", "terminal_cost"] == 0

    assert result.loc["b", "terminal_cost"] == pytest.approx(
        0.0007
    )

    assert result["terminal_cost"].sum() == pytest.approx(
        0.0007
    )


def test_multiple_strategies(sample):

    active, passive, regimes = sample

    result = attribute_economic_regimes(
        {"active": active, "passive": passive},
        regimes,
        ["a", "b", "absent"],
        models=("active", "passive"),
    )

    assert len(result) == 6

    for _, group in result.groupby("strategy"):

        assert group["observations"].sum() == 4

        assert group["variance_share"].sum() == pytest.approx(
            1.0
        )


def test_paired_log_delta(sample):

    active, passive, regimes = sample

    result = paired_log_attribution(
        active,
        passive,
        regimes,
        ["a", "b"],
    )

    expected = (
        active["net_log_return"].sum()
        - passive["net_log_return"].sum()
    )

    assert result["net_log_return_delta"].sum() == pytest.approx(
        expected
    )


def test_identical_strategy_delta(sample):

    active, _, regimes = sample

    result = paired_log_attribution(
        active,
        active,
        regimes,
        ["a", "b"],
    )

    for column in [
        "gross_log_return_delta",
        "log_cost_saving",
        "net_log_return_delta",
        "mean_daily_return_delta",
        "exposure_delta",
        "turnover_delta",
    ]:
        assert result[column].eq(0).all()


def test_paired_cost_saving():

    active = normalize_economic_daily(
        make_daily(cost_rate=0),
        cost_rate=0,
    )

    benchmark = normalize_economic_daily(
        make_daily(cost_rate=0.0007)
    )

    regimes = pd.Series(
        ["a", "a", "b", "b"],
        index=active.index,
        name="test_regime",
    )

    result = paired_log_attribution(
        active,
        benchmark,
        regimes,
        ["a", "b"],
    )

    assert result[
        "gross_log_return_delta"
    ].sum() == pytest.approx(0)

    assert result["log_cost_saving"].sum() == pytest.approx(
        benchmark["log_cost_drag"].sum()
    )

    assert result[
        "net_log_return_delta"
    ].sum() == pytest.approx(
        result["log_cost_saving"].sum()
    )


def test_paired_direction_symmetry(sample):

    active, passive, regimes = sample

    forward = paired_log_attribution(
        active, passive, regimes, ["a", "b"]
    )

    reverse = paired_log_attribution(
        passive, active, regimes, ["a", "b"]
    )

    np.testing.assert_allclose(
        forward["net_log_return_delta"],
        -reverse["net_log_return_delta"],
        atol=1e-12,
    )


def test_paired_absent_regime(sample):

    active, passive, regimes = sample

    result = paired_log_attribution(
        active,
        passive,
        regimes,
        ["a", "b", "absent"],
    ).set_index("regime")

    absent = result.loc["absent"]

    assert absent["observations"] == 0
    assert absent["net_log_return_delta"] == 0
    assert np.isnan(absent["mean_daily_return_delta"])
    assert np.isnan(absent["exposure_delta"])


def test_paired_calendar_mismatch(sample):

    active, passive, regimes = sample

    with pytest.raises(ValueError):
        paired_log_attribution(
            active,
            passive.iloc[1:],
            regimes,
            ["a", "b"],
        )


def test_paired_regime_mismatch(sample):

    active, passive, regimes = sample

    with pytest.raises(ValueError):
        paired_log_attribution(
            active,
            passive,
            regimes.iloc[1:],
            ["a", "b"],
        )


def test_paired_unknown_regime(sample):

    active, passive, regimes = sample

    with pytest.raises(ValueError):
        paired_log_attribution(
            active,
            passive,
            regimes,
            ["a"],
        )


def test_input_not_modified(sample):

    active, passive, regimes = sample

    original = active.copy(deep=True)
    original_regimes = regimes.copy(deep=True)

    attribute(active, regimes)

    paired_log_attribution(
        active,
        passive,
        regimes,
        ["a", "b"],
    )

    pd.testing.assert_frame_equal(active, original)

    pd.testing.assert_series_equal(
        regimes,
        original_regimes,
    )
