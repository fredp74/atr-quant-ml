"""Synthetic chronological tests for EXP007."""

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.backtesting.final_holdout import (
    build_execution_frame,
    frozen_trend_allocation,
)


@pytest.fixture
def sample():
    dates = pd.bdate_range(
        "2020-01-01", periods=900
    )

    rng = np.random.default_rng(42)

    market = pd.DataFrame({
        "Open": 100 * np.exp(
            np.cumsum(rng.normal(0.0003, 0.01, len(dates)))
        ),
    }, index=dates)

    probabilities = pd.Series(
        rng.uniform(0.3, 0.8, len(dates)),
        index=dates,
    )

    boundary = dates[500]

    return market, probabilities, boundary


def test_execution_alignment(sample):
    market, p, boundary = sample

    frame = build_execution_frame(
        market, p, boundary
    )

    assert frame.index[0] == market.index[501]
    assert frame.iloc[0]["source_date"] == boundary
    assert frame.iloc[0]["return_end"] == market.index[502]
    assert frame.index[-1] == market.index[-2]
    assert len(frame) == 398

    np.testing.assert_allclose(
        frame["probability"],
        p.iloc[500:-2],
    )

    expected = (
        market["Open"].shift(-1)
        / market["Open"] - 1
    )

    np.testing.assert_allclose(
        frame["asset_return"],
        expected.loc[frame.index],
    )


def test_regime_warmup(sample):
    market, p, boundary = sample

    frame = build_execution_frame(
        market, p, boundary
    )

    assert frame.iloc[0]["trend_regime"] != "unknown"


def test_future_price_invariance(sample):
    market, p, boundary = sample

    original = build_execution_frame(
        market, p, boundary
    )

    modified = market.copy()

    modified.iloc[700:, 0] *= 2.0

    changed = build_execution_frame(
        modified, p, boundary
    )

    cutoff = market.index[700]

    pd.testing.assert_series_equal(
        original.loc[:cutoff, "trend_regime"],
        changed.loc[:cutoff, "trend_regime"],
    )


def test_missing_prediction_rejected(sample):
    market, p, boundary = sample

    p = p.drop(p.index[600])

    with pytest.raises(
        ValueError, match="Missing holdout"
    ):
        build_execution_frame(
            market, p, boundary
        )


def test_frozen_allocation():
    regimes = pd.Series([
        "bull", "sideways", "bear", "unknown"
    ])

    np.testing.assert_allclose(
        frozen_trend_allocation(regimes),
        [1.0, 0.5, 0.25, 0.0],
    )


def test_invalid_regime():
    with pytest.raises(ValueError):
        frozen_trend_allocation(
            pd.Series(["invalid"])
        )


from atr_quant_ml.backtesting.final_holdout import (
    evaluate_portfolios,
    evaluate_inference,
)


@pytest.fixture
def execution_settings():
    return {
        "initial_capital": 100000,
        "commission_bps": 5,
        "slippage_bps": 2,
        "liquidate_final": True,
    }


@pytest.fixture
def portfolios(sample, execution_settings):
    market, p, boundary = sample

    frame = build_execution_frame(
        market, p, boundary
    )

    daily, metrics, paired = evaluate_portfolios(
        frame,
        0.7855388813096862,
        execution_settings,
    )

    return frame, daily, metrics, paired


def test_eight_portfolios(portfolios):
    frame, daily, metrics, paired = portfolios

    assert len(daily) == 8
    assert len(metrics) == 8
    assert paired.shape == (len(frame), 8)
    assert paired.index.equals(frame.index)


def test_baseline_threshold(portfolios):
    frame, daily, _, _ = portfolios

    expected = (
        frame["probability"] >= 0.60
    ).astype(float)

    np.testing.assert_array_equal(
        daily["exp003_baseline"]["position"],
        expected,
    )


def test_frozen_exposure(portfolios):
    _, daily, _, _ = portfolios

    np.testing.assert_allclose(
        daily["development_exposure_matched"]["position"],
        0.7855388813096862,
    )


def test_long_only_portfolios(portfolios):
    _, daily, _, _ = portfolios

    for result in daily.values():
        assert result["position"].between(0, 1).all()


def test_terminal_liquidation(portfolios):
    _, _, metrics, _ = portfolios

    assert metrics["final_position"].eq(0).all()


def test_equity_reconstruction(portfolios):
    _, daily, _, _ = portfolios

    for result in daily.values():
        expected = (
            100000
            * (1 + result["net_return"]).cumprod()
        )

        np.testing.assert_allclose(
            result["equity"], expected
        )


def test_a06_probability_independence(
    sample, execution_settings
):
    market, p, boundary = sample

    first = build_execution_frame(
        market, p, boundary
    )

    second = build_execution_frame(
        market, 1 - p, boundary
    )

    daily_a, _, _ = evaluate_portfolios(
        first, 0.78, execution_settings
    )

    daily_b, _, _ = evaluate_portfolios(
        second, 0.78, execution_settings
    )

    pd.testing.assert_frame_equal(
        daily_a["A06_frozen"],
        daily_b["A06_frozen"],
    )


def test_primary_inference_family(portfolios):
    _, _, _, paired = portfolios

    config = {
        "primary_strategy": "A06_frozen",
        "benchmarks": [
            name for name in paired.columns
            if name != "A06_frozen"
        ],
        "primary_metric": "sharpe_delta",
        "method": "stationary",
        "block_size": 63,
        "replications": 100,
        "seed": 42,
        "periods_per_year": 252,
        "confidence_level": 0.95,
        "significance_level": 0.05,
    }

    result = evaluate_inference(
        paired, config
    )

    assert len(result) == 7
    assert result["replications"].eq(100).all()
    assert result["metric"].eq("sharpe_delta").all()
    assert result["p_holm"].between(0, 1).all()

    valid = result["testable"]

    assert (
        result.loc[valid, "p_holm"]
        >= result.loc[valid, "p_value"]
    ).all()
