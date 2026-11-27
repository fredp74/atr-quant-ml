"""Passive portfolio benchmarks."""

import numpy as np
import pandas as pd


def constant_exposure_returns(
    market_returns: pd.Series,
    exposure: float,
    cash_annual_rate: float = 0.0,
    periods_per_year: int = 252,
) -> pd.Series:
    """Daily rebalanced market/cash benchmark.

    Returns are gross of rebalancing costs.
    """

    if not np.isfinite(exposure) or not 0 <= exposure <= 1:
        raise ValueError("Exposure must be between 0 and 1")

    if not np.isfinite(cash_annual_rate) or cash_annual_rate <= -1:
        raise ValueError("Invalid cash rate")

    if periods_per_year <= 0:
        raise ValueError("Invalid annualization factor")

    returns = market_returns.astype(float)

    if returns.empty or not np.isfinite(returns).all():
        raise ValueError("Invalid market returns")

    if (returns < -1).any():
        raise ValueError("Invalid simple returns")

    cash_daily = (
        (1 + cash_annual_rate)
        ** (1 / periods_per_year)
        - 1
    )

    result = (
        exposure * returns
        + (1 - exposure) * cash_daily
    )

    return result.rename("passive_benchmark")


def benchmark_equity(
    returns: pd.Series,
    initial_capital: float = 100_000.0,
) -> pd.Series:
    """Compound benchmark returns."""

    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("Invalid initial capital")

    if returns.empty or not np.isfinite(returns).all():
        raise ValueError("Invalid returns")

    if (returns < -1).any():
        raise ValueError("Invalid simple returns")

    return (
        initial_capital
        * (1 + returns).cumprod()
    ).rename("equity")
