import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.regimes.drawdown import (
    classify_drawdown_regime,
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
def drawdowns():
    return series([
        0.0, -0.05, -0.10,
        -0.15, -0.20, -0.35,
    ])


def test_index_preserved(drawdowns):
    result = classify_drawdown_regime(drawdowns)
    assert result.index.equals(drawdowns.index)


def test_output_columns(drawdowns):
    result = classify_drawdown_regime(drawdowns)
    assert list(result.columns) == [
        "drawdown_regime"
    ]


@pytest.mark.parametrize(
    "value, expected",
    [
        (0.0, "normal"),
        (-0.01, "normal"),
        (-0.0999, "normal"),
        (-0.10, "correction"),
        (-0.1001, "correction"),
        (-0.15, "correction"),
        (-0.1999, "correction"),
        (-0.20, "stress"),
        (-0.2001, "stress"),
        (-0.50, "stress"),
        (-1.0, "stress"),
    ],
)
def test_regime_boundaries(value, expected):
    result = classify_drawdown_regime(
        series([value])
    )

    assert result[
        "drawdown_regime"
    ].iloc[0] == expected


def test_custom_thresholds():
    result = classify_drawdown_regime(
        series([0, -0.05, -0.15]),
        correction_threshold=0.05,
        stress_threshold=0.15,
    )

    assert result["drawdown_regime"].tolist() == [
        "normal",
        "correction",
        "stress",
    ]


def test_leading_missing():
    result = classify_drawdown_regime(
        series([np.nan, np.nan, 0, -0.15])
    )

    assert result["drawdown_regime"].tolist() == [
        "unknown",
        "unknown",
        "normal",
        "correction",
    ]


def test_all_missing():
    result = classify_drawdown_regime(
        series([np.nan] * 5)
    )

    assert (
        result["drawdown_regime"] == "unknown"
    ).all()


def test_recovery():
    result = classify_drawdown_regime(
        series([-0.30, -0.15, -0.05, 0.0])
    )

    assert result["drawdown_regime"].tolist() == [
        "stress",
        "correction",
        "normal",
        "normal",
    ]


def test_prefix_invariance(drawdowns):
    full = classify_drawdown_regime(drawdowns)

    partial = classify_drawdown_regime(
        drawdowns.iloc[:4]
    )

    pd.testing.assert_frame_equal(
        full.iloc[:4], partial
    )


def test_future_information_exclusion(drawdowns):
    original = classify_drawdown_regime(drawdowns)

    changed = drawdowns.copy()
    changed.iloc[4:] = -0.90

    modified = classify_drawdown_regime(changed)

    pd.testing.assert_frame_equal(
        original.iloc[:4],
        modified.iloc[:4],
    )


def test_causal_pipeline():
    returns = series([
        0.01, 0.02, -0.03, -0.05,
        0.02, -0.10, -0.20, 0.05,
        0.10, 0.03,
    ])

    original = build_causal_market_frame(returns)

    changed = returns.copy()
    changed.iloc[5:] = -0.40

    modified = build_causal_market_frame(changed)

    first = classify_drawdown_regime(
        original["market_drawdown"]
    )

    second = classify_drawdown_regime(
        modified["market_drawdown"]
    )

    pd.testing.assert_frame_equal(
        first.iloc[:7],
        second.iloc[:7],
    )


def test_pipeline_warmup():
    market = build_causal_market_frame(
        series([0.01] * 5)
    )

    result = classify_drawdown_regime(
        market["market_drawdown"]
    )

    assert result["drawdown_regime"].tolist() == [
        "unknown",
        "unknown",
        "normal",
        "normal",
        "normal",
    ]


def test_input_unchanged(drawdowns):
    original = drawdowns.copy(deep=True)

    classify_drawdown_regime(drawdowns)

    pd.testing.assert_series_equal(
        original, drawdowns
    )


@pytest.mark.parametrize(
    "correction, stress",
    [
        (0, 0.20),
        (-0.10, 0.20),
        (0.20, 0.20),
        (0.30, 0.20),
        (0.10, 1.0),
        (0.10, 1.5),
        (np.nan, 0.20),
        (0.10, np.inf),
        (True, 0.20),
        (0.10, False),
    ],
)
def test_invalid_thresholds(
    drawdowns, correction, stress
):
    with pytest.raises(ValueError):
        classify_drawdown_regime(
            drawdowns,
            correction_threshold=correction,
            stress_threshold=stress,
        )


@pytest.mark.parametrize(
    "value",
    [0.01, 1.0, -1.01, np.inf, -np.inf],
)
def test_invalid_drawdowns(drawdowns, value):
    drawdowns.iloc[0] = value

    with pytest.raises(ValueError):
        classify_drawdown_regime(drawdowns)


def test_internal_missing():
    with pytest.raises(ValueError):
        classify_drawdown_regime(
            series([0, np.nan, -0.20])
        )


def test_duplicate_dates(drawdowns):
    drawdowns.index = pd.DatetimeIndex(
        [drawdowns.index[0]] * len(drawdowns)
    )

    with pytest.raises(ValueError):
        classify_drawdown_regime(drawdowns)


def test_unsorted_dates(drawdowns):
    with pytest.raises(ValueError):
        classify_drawdown_regime(
            drawdowns.iloc[::-1]
        )


def test_empty_series(drawdowns):
    with pytest.raises(ValueError):
        classify_drawdown_regime(
            drawdowns.iloc[:0]
        )


def test_invalid_index(drawdowns):
    with pytest.raises(TypeError):
        classify_drawdown_regime(
            drawdowns.reset_index(drop=True)
        )


def test_invalid_input():
    with pytest.raises(TypeError):
        classify_drawdown_regime(
            [0.0, -0.10]
        )


def test_missing_date(drawdowns):
    dates = drawdowns.index.tolist()
    dates[0] = pd.NaT
    drawdowns.index = pd.DatetimeIndex(dates)

    with pytest.raises(ValueError):
        classify_drawdown_regime(drawdowns)
