"""Portfolio performance and risk analytics."""

import numpy as np
import pandas as pd


def equity_curve(
    returns: pd.Series,
    initial_capital: float = 100000.0,
) -> pd.Series:
    """Compound periodic portfolio returns."""

    if initial_capital <= 0:
        raise ValueError("Invalid initial capital")

    if returns.empty or not np.isfinite(returns).all():
        raise ValueError("Invalid returns")

    if (returns <= -1).any():
        raise ValueError("Portfolio insolvency")

    return initial_capital * (1 + returns).cumprod()


def drawdown(
    equity: pd.Series,
    initial_capital: float = 100000.0,
) -> pd.Series:
    """Calculate percentage drawdown from running peaks."""

    peak = equity.cummax().clip(lower=initial_capital)

    return equity / peak - 1


def performance_metrics(
    returns: pd.Series,
    initial_capital: float = 100000.0,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict:
    """Calculate annualized portfolio performance metrics."""

    equity = equity_curve(returns, initial_capital)
    dd = drawdown(equity, initial_capital)

    n = len(returns)

    total_return = (
        equity.iloc[-1] / initial_capital - 1
    )

    cagr = (
        (1 + total_return) ** (periods_per_year / n)
        - 1
    )

    daily_rf = (
        (1 + risk_free_rate) ** (1 / periods_per_year)
        - 1
    )

    excess = returns - daily_rf

    volatility = (
        returns.std(ddof=0)
        * np.sqrt(periods_per_year)
    )

    excess_std = excess.std(ddof=0)

    downside = np.minimum(excess.to_numpy(), 0)

    downside_deviation = np.sqrt(
        np.mean(downside ** 2)
    )

    sharpe = (
        excess.mean() / excess_std
        * np.sqrt(periods_per_year)
        if excess_std > 0 else None
    )

    sortino = (
        excess.mean() / downside_deviation
        * np.sqrt(periods_per_year)
        if downside_deviation > 0 else None
    )

    max_drawdown = float(dd.min())

    calmar = (
        cagr / abs(max_drawdown)
        if max_drawdown < 0 else None
    )

    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())

    return {
        "initial_capital": float(initial_capital),
        "final_equity": float(equity.iloc[-1]),
        "total_return": float(total_return),
        "cagr": float(cagr),
        "annual_volatility": float(volatility),
        "max_drawdown": max_drawdown,
        "sharpe": float(sharpe) if sharpe is not None else None,
        "sortino": float(sortino) if sortino is not None else None,
        "calmar": float(calmar) if calmar is not None else None,
        "profit_factor": float(gains / losses) if losses > 0 else None,
        "positive_day_ratio": float((returns > 0).mean()),
        "observations": int(n),
    }
