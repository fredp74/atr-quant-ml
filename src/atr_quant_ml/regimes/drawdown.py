"""Causal market drawdown regime detection.

ATR Quant ML
BUILD 012 - EXP005
AlgoTradingResearch.com
"""

from numbers import Real

import numpy as np
import pandas as pd


def classify_drawdown_regime(
    market_drawdown: pd.Series,
    correction_threshold: float = 0.10,
    stress_threshold: float = 0.20,
) -> pd.DataFrame:
    """Classify causally aligned market drawdowns.

    Thresholds are positive drawdown magnitudes.
    Input drawdowns must be between -1 and 0.

    No additional information lag is applied.
    """

    if not isinstance(market_drawdown, pd.Series):
        raise TypeError("market_drawdown must be a Series")

    if market_drawdown.empty:
        raise ValueError("market_drawdown cannot be empty")

    if not isinstance(
        market_drawdown.index, pd.DatetimeIndex
    ):
        raise TypeError("A DatetimeIndex is required")

    if market_drawdown.index.hasnans:
        raise ValueError("Missing dates are not allowed")

    if not market_drawdown.index.is_unique:
        raise ValueError("Duplicate dates are not allowed")

    if not market_drawdown.index.is_monotonic_increasing:
        raise ValueError("Dates must be sorted")

    for threshold in [
        correction_threshold,
        stress_threshold,
    ]:
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, Real)
            or not np.isfinite(threshold)
            or not 0 < threshold < 1
        ):
            raise ValueError("Invalid drawdown threshold")

    if correction_threshold >= stress_threshold:
        raise ValueError("Thresholds must be ordered")

    drawdown = market_drawdown.astype(float)

    valid = drawdown.dropna()

    if not np.isfinite(valid.to_numpy()).all():
        raise ValueError("Drawdowns must be finite")

    if ((valid < -1.0) | (valid > 0.0)).any():
        raise ValueError("Drawdowns must be in [-1, 0]")

    if drawdown.notna().any():
        first_valid = drawdown.first_valid_index()

        if drawdown.loc[first_valid:].isna().any():
            raise ValueError("Internal missing values")

    regime = pd.Series(
        "unknown",
        index=drawdown.index,
        dtype="string",
    )

    regime.loc[drawdown.notna()] = "normal"

    regime.loc[
        drawdown <= -correction_threshold
    ] = "correction"

    regime.loc[
        drawdown <= -stress_threshold
    ] = "stress"

    return pd.DataFrame(
        {
            "drawdown_regime": regime,
        },
        index=drawdown.index,
    )
