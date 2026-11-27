"""Backtesting adapter for execution-aligned signal policies."""

import numpy as np
import pandas as pd

from atr_quant_ml.signals import (
    SignalPolicy,
    apply_signal_policy,
)

from atr_quant_ml.risk import (
    equity_curve,
    drawdown,
    performance_metrics,
)


def backtest_positions(
    asset_returns: pd.Series,
    positions: pd.Series,
    commission_bps: float = 5.0,
    slippage_bps: float = 2.0,
    initial_capital: float = 100000.0,
    initial_position: int = 0,
    liquidate_final: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate execution-aligned long-only positions.

    Positions must already be aligned with asset returns.

    No additional execution shift is applied.

    Transaction costs follow the historical backtesting
    engine's multiplicative convention.
    """

    if not isinstance(asset_returns, pd.Series):
        raise TypeError("Expected asset returns Series")

    if not isinstance(positions, pd.Series):
        raise TypeError("Expected positions Series")

    if asset_returns.empty:
        raise ValueError("No asset returns")

    if not asset_returns.index.equals(positions.index):
        raise ValueError("Misaligned timestamps")

    if not asset_returns.index.is_unique:
        raise ValueError("Duplicate timestamps")

    if not asset_returns.index.is_monotonic_increasing:
        raise ValueError("Unsorted timestamps")

    asset = asset_returns.to_numpy(dtype=float)
    position = positions.to_numpy(dtype=float)

    if not np.isfinite(asset).all():
        raise ValueError("Non-finite asset returns")

    if (asset <= -1).any():
        raise ValueError("Invalid asset returns")

    if not np.isfinite(position).all():
        raise ValueError("Non-finite positions")

    if not np.isin(position, [0, 1]).all():
        raise ValueError("Positions must be binary")

    if initial_position not in (0, 1):
        raise ValueError("Invalid initial position")

    if not isinstance(liquidate_final, bool):
        raise ValueError("Invalid liquidation flag")

    costs = np.asarray(
        [commission_bps, slippage_bps],
        dtype=float,
    )

    if not np.isfinite(costs).all():
        raise ValueError("Non-finite transaction costs")

    if (costs < 0).any():
        raise ValueError("Negative transaction costs")

    cost_rate = costs.sum() / 10000

    if cost_rate >= 1:
        raise ValueError("Excessive transaction costs")

    if (
        not np.isfinite(initial_capital)
        or initial_capital <= 0
    ):
        raise ValueError("Invalid initial capital")

    entry_turnover = np.abs(
        np.diff(position, prepend=initial_position)
    )

    turnover = entry_turnover.copy()

    cost = entry_turnover * cost_rate

    gross = position * asset

    net = (1 - cost) * (1 + gross) - 1

    terminal_turnover = 0.0
    terminal_cost = 0.0

    if liquidate_final:

        terminal_turnover = abs(position[-1])
        terminal_cost = terminal_turnover * cost_rate

        net[-1] = (
            (1 + net[-1])
            * (1 - terminal_cost)
            - 1
        )

        turnover[-1] += terminal_turnover

    frame = pd.DataFrame(
        {
            "position": position,
            "asset_return": asset,
            "turnover": turnover,
            "cost": cost,
            "gross_return": gross,
            "net_return": net,
        },
        index=asset_returns.index,
    )

    frame["equity"] = equity_curve(
        frame["net_return"],
        initial_capital,
    )

    frame["drawdown"] = drawdown(
        frame["equity"],
        initial_capital,
    )

    metrics = performance_metrics(
        frame["net_return"],
        initial_capital,
    )

    metrics["turnover"] = float(turnover.sum())

    metrics["market_exposure"] = float(
        position.mean()
    )

    metrics["terminal_turnover"] = float(
        terminal_turnover
    )

    metrics["terminal_cost"] = float(
        terminal_cost
    )

    metrics["final_position"] = float(
        0 if liquidate_final else position[-1]
    )

    return frame, metrics


def run_policy_backtest(
    probabilities: pd.Series,
    asset_returns: pd.Series,
    policy: SignalPolicy | None = None,
    commission_bps: float = 5.0,
    slippage_bps: float = 2.0,
    initial_capital: float = 100000.0,
    liquidate_final: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate a signal policy from an initial cash state."""

    signals = apply_signal_policy(
        probabilities,
        policy,
    )

    frame, metrics = backtest_positions(
        asset_returns=asset_returns,
        positions=signals["position"],
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
        initial_capital=initial_capital,
        liquidate_final=liquidate_final,
    )

    for i, name in enumerate(
        ["probability", "raw_signal", "confirmed_signal"]
    ):
        frame.insert(i, name, signals[name])

    return frame, metrics
