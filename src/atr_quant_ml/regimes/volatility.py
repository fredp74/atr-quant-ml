"""Causal volatility regime detection.

ATR Quant ML
BUILD 012 - EXP005
AlgoTradingResearch.com
"""

from numbers import Integral, Real

import numpy as np
import pandas as pd


def classify_volatility_regime(
    known_returns: pd.Series,
    rolling_window: int = 21,
    periods_per_year: int = 252,
    low_threshold: float = 0.15,
    high_threshold: float = 0.25,
    ddof: int = 1,
) -> pd.DataFrame:
    """Classify volatility using causally aligned returns.

    The input must contain only returns available
    at the prediction date.

    No additional information lag is applied.
    """

    if not isinstance(known_returns, pd.Series):
        raise TypeError("known_returns must be a Series")

    if known_returns.empty:
        raise ValueError("known_returns cannot be empty")

    if not isinstance(
        known_returns.index, pd.DatetimeIndex
    ):
        raise TypeError("A DatetimeIndex is required")

    if known_returns.index.hasnans:
        raise ValueError("Missing dates are not allowed")

    if not known_returns.index.is_unique:
        raise ValueError("Duplicate dates are not allowed")

    if not known_returns.index.is_monotonic_increasing:
        raise ValueError("Dates must be sorted")

    if (
        isinstance(rolling_window, bool)
        or not isinstance(rolling_window, Integral)
        or rolling_window < 2
    ):
        raise ValueError("Invalid rolling window")

    if (
        isinstance(periods_per_year, bool)
        or not isinstance(periods_per_year, Integral)
        or periods_per_year < 1
    ):
        raise ValueError("Invalid periods per year")

    if (
        isinstance(ddof, bool)
        or not isinstance(ddof, Integral)
        or not 0 <= ddof < rolling_window
    ):
        raise ValueError("Invalid ddof")

    for threshold in [low_threshold, high_threshold]:
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, Real)
            or not np.isfinite(threshold)
            or threshold <= 0
        ):
            raise ValueError("Invalid volatility threshold")

    if low_threshold >= high_threshold:
        raise ValueError("Thresholds must be ordered")

    returns = known_returns.astype(float)

    valid = returns.dropna()

    if not np.isfinite(valid.to_numpy()).all():
        raise ValueError("Returns must be finite")

    if (valid <= -1.0).any():
        raise ValueError("Returns must exceed -100%")

    if returns.notna().any():
        first_valid = returns.first_valid_index()

        if returns.loc[first_valid:].isna().any():
            raise ValueError("Internal missing values")

    volatility = (
        returns.rolling(
            window=rolling_window,
            min_periods=rolling_window,
        ).std(ddof=ddof)
        * np.sqrt(periods_per_year)
    )

    if not np.isfinite(
        volatility.dropna().to_numpy()
    ).all():
        raise ValueError("Non-finite volatility")

    regime = pd.Series(
        "unknown",
        index=returns.index,
        dtype="string",
    )

    regime.loc[volatility.notna()] = "medium"

    regime.loc[
        volatility < low_threshold
    ] = "low"

    regime.loc[
        volatility >= high_threshold
    ] = "high"

    return pd.DataFrame(
        {
            "annualized_volatility": volatility,
            "volatility_regime": regime,
        },
        index=returns.index,
    )
