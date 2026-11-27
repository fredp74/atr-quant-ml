import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.regimes.volatility import (
    classify_volatility_regime,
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
def returns():
    return series([
        0.01, -0.01, 0.02,
        -0.02, 0.03, -0.03,
    ])


def test_index_preserved(returns):
    result = classify_volatility_regime(returns, 3)
    assert result.index.equals(returns.index)


def test_output_columns(returns):
    result = classify_volatility_regime(returns, 3)

    assert list(result.columns) == [
        "annualized_volatility",
        "volatility_regime",
    ]


def test_warmup(returns):
    result = classify_volatility_regime(returns, 3)

    assert (
        result["volatility_regime"].iloc[:2]
        == "unknown"
    ).all()

    assert (
        result["annualized_volatility"].iloc[:2]
        .isna().all()
    )


def test_annualization(returns):
    result = classify_volatility_regime(returns, 3)

    expected = (
        np.std(returns.iloc[:3], ddof=1)
        * np.sqrt(252)
    )

    assert result[
        "annualized_volatility"
    ].iloc[2] == pytest.approx(expected)


def test_low_volatility():
    result = classify_volatility_regime(
        series([0.001, -0.001, 0.001]), 3
    )

    assert result[
        "volatility_regime"
    ].iloc[-1] == "low"


def test_medium_volatility():
    result = classify_volatility_regime(
        series([-0.012, 0.0, 0.012]), 3
    )

    assert result[
        "volatility_regime"
    ].iloc[-1] == "medium"


def test_high_volatility():
    result = classify_volatility_regime(
        series([-0.03, 0.0, 0.03]), 3
    )

    assert result[
        "volatility_regime"
    ].iloc[-1] == "high"


def test_constant_returns():
    result = classify_volatility_regime(
        series([0.01] * 5), 3
    )

    assert result[
        "annualized_volatility"
    ].iloc[-1] == pytest.approx(0)

    assert result[
        "volatility_regime"
    ].iloc[-1] == "low"


@pytest.mark.parametrize(
    "threshold, expected",
    [(0.15, "medium"), (0.25, "high")],
)
def test_threshold_boundaries(threshold, expected):
    result = classify_volatility_regime(
        series([-threshold, threshold]),
        rolling_window=2,
        periods_per_year=1,
        ddof=0,
    )

    assert result[
        "volatility_regime"
    ].iloc[-1] == expected


def test_custom_annualization(returns):
    result = classify_volatility_regime(
        returns, 3, periods_per_year=365
    )

    expected = (
        np.std(returns.iloc[:3], ddof=1)
        * np.sqrt(365)
    )

    assert result[
        "annualized_volatility"
    ].iloc[2] == pytest.approx(expected)


def test_population_std(returns):
    result = classify_volatility_regime(
        returns, 3, ddof=0
    )

    expected = (
        np.std(returns.iloc[:3], ddof=0)
        * np.sqrt(252)
    )

    assert result[
        "annualized_volatility"
    ].iloc[2] == pytest.approx(expected)


def test_leading_missing():
    result = classify_volatility_regime(
        series([np.nan, np.nan, 0.01, 0.01, 0.01]),
        3,
    )

    assert (
        result["volatility_regime"].iloc[:4]
        == "unknown"
    ).all()

    assert result[
        "volatility_regime"
    ].iloc[-1] == "low"


def test_insufficient_history(returns):
    result = classify_volatility_regime(returns, 21)

    assert (
        result["volatility_regime"] == "unknown"
    ).all()


def test_all_missing():
    result = classify_volatility_regime(
        series([np.nan] * 5), 3
    )

    assert (
        result["volatility_regime"] == "unknown"
    ).all()


def test_prefix_invariance(returns):
    full = classify_volatility_regime(returns, 3)

    partial = classify_volatility_regime(
        returns.iloc[:4], 3
    )

    pd.testing.assert_frame_equal(
        full.iloc[:4], partial
    )


def test_future_return_exclusion(returns):
    original = classify_volatility_regime(returns, 3)

    changed = returns.copy()
    changed.iloc[4:] = 0.50

    modified = classify_volatility_regime(changed, 3)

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

    first = classify_volatility_regime(
        original["known_return"], 3
    )

    second = classify_volatility_regime(
        modified["known_return"], 3
    )

    pd.testing.assert_frame_equal(
        first.iloc[:7],
        second.iloc[:7],
    )


@pytest.mark.parametrize(
    "window", [0, 1, -1, 2.5, True]
)
def test_invalid_window(returns, window):
    with pytest.raises(ValueError):
        classify_volatility_regime(returns, window)


@pytest.mark.parametrize(
    "periods", [0, -1, 2.5, True]
)
def test_invalid_annualization(returns, periods):
    with pytest.raises(ValueError):
        classify_volatility_regime(
            returns, 3, periods_per_year=periods
        )


@pytest.mark.parametrize(
    "ddof", [-1, 3, 4, 0.5, True]
)
def test_invalid_ddof(returns, ddof):
    with pytest.raises(ValueError):
        classify_volatility_regime(
            returns, 3, ddof=ddof
        )


@pytest.mark.parametrize(
    "low, high",
    [
        (0, 0.25),
        (-0.1, 0.25),
        (0.25, 0.25),
        (0.30, 0.25),
        (np.nan, 0.25),
        (0.15, np.inf),
        (True, 0.25),
    ],
)
def test_invalid_thresholds(returns, low, high):
    with pytest.raises(ValueError):
        classify_volatility_regime(
            returns,
            3,
            low_threshold=low,
            high_threshold=high,
        )


@pytest.mark.parametrize(
    "value", [np.inf, -np.inf, -1.0, -1.5]
)
def test_invalid_returns(returns, value):
    returns.iloc[0] = value

    with pytest.raises(ValueError):
        classify_volatility_regime(returns, 3)


def test_internal_missing():
    with pytest.raises(ValueError):
        classify_volatility_regime(
            series([0.01, np.nan, 0.02]), 2
        )


def test_duplicate_dates(returns):
    returns.index = pd.DatetimeIndex(
        [returns.index[0]] * len(returns)
    )

    with pytest.raises(ValueError):
        classify_volatility_regime(returns, 3)


def test_unsorted_dates(returns):
    with pytest.raises(ValueError):
        classify_volatility_regime(
            returns.iloc[::-1], 3
        )


def test_empty_series(returns):
    with pytest.raises(ValueError):
        classify_volatility_regime(
            returns.iloc[:0], 3
        )


def test_invalid_index(returns):
    with pytest.raises(TypeError):
        classify_volatility_regime(
            returns.reset_index(drop=True), 3
        )


def test_invalid_input():
    with pytest.raises(TypeError):
        classify_volatility_regime(
            [0.01, 0.02], 2
        )


def test_missing_date(returns):
    dates = returns.index.tolist()
    dates[0] = pd.NaT
    returns.index = pd.DatetimeIndex(dates)

    with pytest.raises(ValueError):
        classify_volatility_regime(returns, 3)
