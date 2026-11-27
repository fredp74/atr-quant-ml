import pandas as pd
import pytest

from atr_quant_ml.risk.exposure import (
    market_exposure,
    net_exposure,
    exposure_statistics,
)


def test_market_exposure():
    positions = pd.Series([1, 0, 1, 0])
    assert market_exposure(positions) == 0.5


def test_signed_exposure():
    positions = pd.Series([1, -1, 0, 0])
    assert market_exposure(positions) == 0.5
    assert net_exposure(positions) == 0.0


def test_exposure_statistics():
    positions = pd.Series([1, -1, 0, 0])
    result = exposure_statistics(positions)

    assert result["long_ratio"] == 0.25
    assert result["short_ratio"] == 0.25
    assert result["neutral_ratio"] == 0.5
    assert result["turnover"] == 4.0


def test_invalid_positions():
    with pytest.raises(ValueError):
        market_exposure(pd.Series([1, float("nan")]))


def test_empty_positions():
    with pytest.raises(ValueError):
        market_exposure(pd.Series([], dtype=float))
