"""Causal market data foundation for regime classification."""

from numbers import Integral, Real

import numpy as np
import pandas as pd


def build_causal_market_frame(
    asset_returns: pd.Series,
    information_lag: int = 2,
    initial_index_value: float = 100.0,
) -> pd.DataFrame:
    """Construct a market frame using only available returns.

    Returns are indexed by execution date and represent
    open-to-next-open market returns.

    A two-observation lag ensures that the latest included
    return has matured by the preceding prediction date,
    assuming consecutive trading sessions.
    """

    if not isinstance(asset_returns, pd.Series):
        raise TypeError("asset_returns must be a pandas Series")

    if asset_returns.empty:
        raise ValueError("asset_returns cannot be empty")

    if not isinstance(asset_returns.index, pd.DatetimeIndex):
        raise TypeError("A DatetimeIndex is required")

    if asset_returns.index.hasnans:
        raise ValueError("Missing dates are not allowed")

    if not asset_returns.index.is_unique:
        raise ValueError("Duplicate dates are not allowed")

    if not asset_returns.index.is_monotonic_increasing:
        raise ValueError("Dates must be sorted")

    if (
        isinstance(information_lag, bool)
        or not isinstance(information_lag, Integral)
        or information_lag < 2
    ):
        raise ValueError("information_lag must be at least 2")

    if (
        isinstance(initial_index_value, bool)
        or not isinstance(initial_index_value, Real)
        or not np.isfinite(initial_index_value)
        or initial_index_value <= 0
    ):
        raise ValueError("Invalid initial index value")

    returns = asset_returns.astype(float)

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Returns must be finite")

    if (returns <= -1.0).any():
        raise ValueError("Returns must be greater than -100%")

    known_returns = returns.shift(information_lag)

    market_index = (
        initial_index_value
        * (1.0 + known_returns).cumprod()
    )

    if not np.isfinite(market_index.dropna()).all():
        raise ValueError("Non-finite reconstructed index")

    running_peak = market_index.cummax().clip(
        lower=initial_index_value
    )

    drawdown = market_index / running_peak - 1.0

    return pd.DataFrame(
        {
            "known_return": known_returns,
            "market_index": market_index,
            "running_peak": running_peak,
            "market_drawdown": drawdown,
        },
        index=returns.index,
    )
