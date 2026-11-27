"""Causal trend regime detection.

ATR Quant ML
BUILD 012 - EXP005
AlgoTradingResearch.com
"""

from numbers import Integral, Real

import numpy as np
import pandas as pd


def classify_trend_regime(
    market_index: pd.Series,
    moving_average_window: int = 200,
    neutral_band: float = 0.02,
) -> pd.DataFrame:
    """Classify a causally aligned market index.

    The input must already be aligned to the information
    available at the prediction date.

    No additional information lag is applied here.
    """

    if not isinstance(market_index, pd.Series):
        raise TypeError("market_index must be a Series")

    if market_index.empty:
        raise ValueError("market_index cannot be empty")

    if not isinstance(market_index.index, pd.DatetimeIndex):
        raise TypeError("A DatetimeIndex is required")

    if market_index.index.hasnans:
        raise ValueError("Missing dates are not allowed")

    if not market_index.index.is_unique:
        raise ValueError("Duplicate dates are not allowed")

    if not market_index.index.is_monotonic_increasing:
        raise ValueError("Dates must be sorted")

    if (
        isinstance(moving_average_window, bool)
        or not isinstance(moving_average_window, Integral)
        or moving_average_window < 2
    ):
        raise ValueError("Invalid moving average window")

    if (
        isinstance(neutral_band, bool)
        or not isinstance(neutral_band, Real)
        or not np.isfinite(neutral_band)
        or not 0 <= neutral_band < 1
    ):
        raise ValueError("Invalid neutral band")

    prices = market_index.astype(float)

    valid = prices.dropna()

    if not np.isfinite(valid.to_numpy()).all():
        raise ValueError("Index values must be finite")

    if (valid <= 0).any():
        raise ValueError("Index values must be positive")

    if prices.notna().any():
        first_valid = prices.first_valid_index()

        if prices.loc[first_valid:].isna().any():
            raise ValueError("Internal missing values")

    moving_average = prices.rolling(
        window=moving_average_window,
        min_periods=moving_average_window,
    ).mean()

    distance = prices / moving_average - 1.0

    regime = pd.Series(
        "unknown",
        index=prices.index,
        dtype="string",
    )

    regime.loc[distance.notna()] = "sideways"

    upper = moving_average * (1.0 + neutral_band)
    lower = moving_average * (1.0 - neutral_band)

    regime.loc[prices > upper] = "bull"
    regime.loc[prices < lower] = "bear"

    return pd.DataFrame(
        {
            "trend_sma": moving_average,
            "trend_distance": distance,
            "trend_regime": regime,
        },
        index=prices.index,
    )
