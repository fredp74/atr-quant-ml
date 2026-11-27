import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.regimes.trend import (
    classify_trend_regime,
)

from atr_quant_ml.regimes.classification import (
    build_causal_market_frame,
)


def series(values):
    return pd.Series(
        values,
        index=pd.bdate_range(
            "2020-01-01",
            periods=len(values),
        ),
        dtype=float,
    )


@pytest.fixture
def prices():
    return series([100, 100, 100, 110, 90, 100])


def test_index_preserved(prices):
    result = classify_trend_regime(prices, 3)
    assert result.index.equals(prices.index)


def test_output_columns(prices):
    result = classify_trend_regime(prices, 3)
    assert list(result.columns) == [
        "trend_sma",
        "trend_distance",
        "trend_regime",
    ]


def test_warmup(prices):
    result = classify_trend_regime(prices, 3)
    assert result["trend_sma"].iloc[:2].isna().all()
    assert (
        result["trend_regime"].iloc[:2] == "unknown"
    ).all()


def test_moving_average(prices):
    result = classify_trend_regime(prices, 3)
    assert result["trend_sma"].iloc[3] == pytest.approx(
        310 / 3
    )


def test_distance(prices):
    result = classify_trend_regime(prices, 3)
    assert result["trend_distance"].iloc[3] == pytest.approx(
        110 / (310 / 3) - 1
    )


def test_bull():
    result = classify_trend_regime(
        series([100, 100, 120]), 3
    )
    assert result["trend_regime"].iloc[-1] == "bull"


def test_bear():
    result = classify_trend_regime(
        series([100, 100, 80]), 3
    )
    assert result["trend_regime"].iloc[-1] == "bear"


def test_sideways():
    result = classify_trend_regime(
        series([100, 100, 100]), 3
    )
    assert result["trend_regime"].iloc[-1] == "sideways"


@pytest.mark.parametrize(
    "values",
    [[98, 102], [102, 98]],
)
def test_inclusive_boundaries(values):
    result = classify_trend_regime(
        series(values), 2, 0.02
    )
    assert result["trend_regime"].iloc[-1] == "sideways"


def test_neutral_band():
    data = series([100, 100, 110])

    narrow = classify_trend_regime(data, 3, 0.01)
    wide = classify_trend_regime(data, 3, 0.10)

    assert narrow["trend_regime"].iloc[-1] == "bull"
    assert wide["trend_regime"].iloc[-1] == "sideways"


def test_leading_missing_values():
    result = classify_trend_regime(
        series([np.nan, np.nan, 100, 100, 100]),
        3,
    )
    assert (
        result["trend_regime"].iloc[:4] == "unknown"
    ).all()
    assert result["trend_regime"].iloc[-1] == "sideways"


def test_insufficient_history():
    result = classify_trend_regime(
        series([100, 110]), 200
    )
    assert (result["trend_regime"] == "unknown").all()


def test_all_missing():
    result = classify_trend_regime(
        series([np.nan, np.nan]), 3
    )
    assert (result["trend_regime"] == "unknown").all()


def test_prefix_invariance(prices):
    full = classify_trend_regime(prices, 3)
    partial = classify_trend_regime(prices.iloc[:4], 3)

    pd.testing.assert_frame_equal(
        full.iloc[:4],
        partial,
    )


def test_future_price_exclusion(prices):
    original = classify_trend_regime(prices, 3)

    changed = prices.copy()
    changed.iloc[4:] = 1000

    modified = classify_trend_regime(changed, 3)

    pd.testing.assert_frame_equal(
        original.iloc[:4],
        modified.iloc[:4],
    )


def test_causal_pipeline():
    returns = series([0.01] * 10)

    original = build_causal_market_frame(returns)

    changed = returns.copy()
    changed.iloc[5:] = -0.20

    modified = build_causal_market_frame(changed)

    trend_original = classify_trend_regime(
        original["market_index"], 3
    )

    trend_modified = classify_trend_regime(
        modified["market_index"], 3
    )

    pd.testing.assert_frame_equal(
        trend_original.iloc[:7],
        trend_modified.iloc[:7],
    )


def test_scale_invariance(prices):
    original = classify_trend_regime(prices, 3)
    scaled = classify_trend_regime(prices * 10, 3)

    pd.testing.assert_series_equal(
        original["trend_regime"],
        scaled["trend_regime"],
    )


@pytest.mark.parametrize(
    "window", [0, 1, -1, 2.5, True]
)
def test_invalid_window(prices, window):
    with pytest.raises(ValueError):
        classify_trend_regime(prices, window)


@pytest.mark.parametrize(
    "band", [-0.01, 1.0, np.nan, np.inf, True]
)
def test_invalid_band(prices, band):
    with pytest.raises(ValueError):
        classify_trend_regime(prices, 3, band)


@pytest.mark.parametrize(
    "value", [0, -100, np.inf, -np.inf]
)
def test_invalid_prices(prices, value):
    prices.iloc[0] = value

    with pytest.raises(ValueError):
        classify_trend_regime(prices, 3)


def test_internal_missing():
    with pytest.raises(ValueError):
        classify_trend_regime(
            series([100, np.nan, 110]), 2
        )


def test_duplicate_dates(prices):
    prices.index = pd.DatetimeIndex(
        [prices.index[0]] * len(prices)
    )

    with pytest.raises(ValueError):
        classify_trend_regime(prices, 3)


def test_unsorted_dates(prices):
    with pytest.raises(ValueError):
        classify_trend_regime(prices.iloc[::-1], 3)


def test_empty_series(prices):
    with pytest.raises(ValueError):
        classify_trend_regime(prices.iloc[:0], 3)


def test_invalid_index(prices):
    with pytest.raises(TypeError):
        classify_trend_regime(
            prices.reset_index(drop=True), 3
        )


def test_invalid_input():
    with pytest.raises(TypeError):
        classify_trend_regime([100, 110], 2)


def test_missing_date(prices):
    dates = prices.index.tolist()
    dates[0] = pd.NaT
    prices.index = pd.DatetimeIndex(dates)

    with pytest.raises(ValueError):
        classify_trend_regime(prices, 3)
