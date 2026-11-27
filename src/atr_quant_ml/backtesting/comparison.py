"""Passive allocation benchmarks for quantitative research."""

import numpy as np
import pandas as pd

from atr_quant_ml.risk.metrics import (
    equity_curve,
    drawdown,
    performance_metrics,
)


def volatility_matched_weight(
    asset_returns: pd.Series,
    strategy_returns: pd.Series,
    max_allocation: float = 1.0,
) -> float:
    """Estimate an ex-post volatility-matched allocation."""

    if not asset_returns.index.equals(strategy_returns.index):
        raise ValueError("Return dates do not match")

    if not 0 <= max_allocation <= 1:
        raise ValueError("Invalid maximum allocation")

    if asset_returns.empty:
        raise ValueError("Empty returns")

    if not np.isfinite(asset_returns).all():
        raise ValueError("Invalid asset returns")

    if not np.isfinite(strategy_returns).all():
        raise ValueError("Invalid strategy returns")

    asset_vol = asset_returns.std(ddof=0)
    strategy_vol = strategy_returns.std(ddof=0)

    if asset_vol <= 0:
        raise ValueError("Zero asset volatility")

    return float(
        np.clip(
            strategy_vol / asset_vol,
            0,
            max_allocation,
        )
    )


def passive_allocation(
    asset_returns: pd.Series,
    allocation: float,
    initial_capital: float = 100000.0,
    commission_bps: float = 5.0,
    slippage_bps: float = 2.0,
) -> tuple[pd.DataFrame, dict]:
    """Daily rebalanced passive allocation with cash at zero yield."""

    if not 0 <= allocation <= 1:
        raise ValueError("Invalid allocation")

    if min(commission_bps, slippage_bps) < 0:
        raise ValueError("Invalid costs")

    if asset_returns.empty:
        raise ValueError("Empty asset returns")

    if not asset_returns.index.is_unique:
        raise ValueError("Duplicate timestamps")

    if not asset_returns.index.is_monotonic_increasing:
        raise ValueError("Unsorted timestamps")

    if not np.isfinite(asset_returns).all():
        raise ValueError("Invalid asset returns")

    if (asset_returns <= -1).any():
        raise ValueError("Invalid asset price change")

    cost_rate = (
        commission_bps + slippage_bps
    ) / 10000

    frame = pd.DataFrame(
        {"asset_return": asset_returns}
    )

    frame["position"] = allocation

    # Portfolio weight after the previous market move.
    drifted_weight = (
        allocation * (1 + asset_returns)
        / (1 + allocation * asset_returns)
    )

    previous_weight = drifted_weight.shift(1).fillna(0.0)

    frame["turnover"] = (
        allocation - previous_weight
    ).abs()

    frame["cost"] = (
        frame["turnover"] * cost_rate
    )

    frame["gross_return"] = (
        allocation * frame["asset_return"]
    )

    frame["net_return"] = (
        (1 - frame["cost"])
        * (1 + frame["gross_return"])
        - 1
    )

    # Liquidation at the terminal open.
    exit_turnover = float(drifted_weight.iloc[-1])
    exit_cost = exit_turnover * cost_rate

    last = frame.index[-1]

    frame.loc[last, "net_return"] = (
        (1 + frame.loc[last, "net_return"])
        * (1 - exit_cost)
        - 1
    )

    frame.loc[last, "turnover"] += exit_turnover

    frame["equity"] = equity_curve(
        frame["net_return"], initial_capital
    )

    frame["drawdown"] = drawdown(
        frame["equity"], initial_capital
    )

    metrics = performance_metrics(
        frame["net_return"], initial_capital
    )

    metrics["market_exposure"] = float(allocation)
    metrics["turnover"] = float(
        frame["turnover"].sum()
    )

    return frame, metrics
