"""Causal volatility-targeted portfolio allocation.

ATR Quant ML
BUILD 013 - EXP006
AlgoTradingResearch.com
"""

from numbers import Real

import numpy as np
import pandas as pd

from atr_quant_ml.regimes.classification import (
    build_causal_market_frame,
)
from atr_quant_ml.regimes.volatility import (
    classify_volatility_regime,
)


def estimate_causal_volatility(
    asset_returns: pd.Series,
    rolling_window: int = 21,
    information_lag: int = 2,
) -> pd.Series:
    """Estimate annualized volatility before execution."""

    causal = build_causal_market_frame(
        asset_returns,
        information_lag=information_lag,
    )

    result = classify_volatility_regime(
        causal["known_return"],
        rolling_window=rolling_window,
        periods_per_year=252,
        ddof=1,
    )

    return result["annualized_volatility"].rename(
        "estimated_volatility"
    )


def volatility_target_allocations(
    signals: pd.Series,
    volatility: pd.Series,
    target_volatility: float = 0.15,
    maximum_allocation: float = 1.0,
    volatility_floor: float = 0.01,
) -> pd.Series:
    """Convert binary signals into causal market weights.

    Missing volatility estimates imply cash.
    No leverage or short selling is permitted.
    """

    if not isinstance(signals, pd.Series):
        raise TypeError("Expected signal Series")

    if not isinstance(volatility, pd.Series):
        raise TypeError("Expected volatility Series")

    if signals.empty:
        raise ValueError("Empty allocation inputs")

    if not signals.index.equals(volatility.index):
        raise ValueError("Allocation index mismatch")

    if (
        signals.index.hasnans
        or not signals.index.is_unique
        or not signals.index.is_monotonic_increasing
    ):
        raise ValueError("Invalid allocation chronology")

    for value in (
        target_volatility,
        maximum_allocation,
        volatility_floor,
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError("Invalid allocation parameter")

    if maximum_allocation > 1:
        raise ValueError("Leverage is not permitted")

    signal = signals.astype(float)
    risk = volatility.astype(float)

    if not signal.isin([0.0, 1.0]).all():
        raise ValueError("Expected binary signals")

    known = risk.dropna()

    if not np.isfinite(known).all():
        raise ValueError("Invalid volatility")

    if (known < 0).any():
        raise ValueError("Negative volatility")

    multiplier = (
        target_volatility
        / risk.clip(lower=volatility_floor)
    ).clip(upper=maximum_allocation)

    weights = (
        signal * multiplier.fillna(0.0)
    ).rename("allocation")

    if not weights.between(0, 1).all():
        raise ValueError("Invalid portfolio allocation")

    return weights
