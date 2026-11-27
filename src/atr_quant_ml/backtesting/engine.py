"""Daily exposure backtesting engine."""

import numpy as np
import pandas as pd

from atr_quant_ml.risk import (
    equity_curve,
    drawdown,
    performance_metrics,
)


def run_backtest(
    market: pd.DataFrame,
    probabilities: pd.Series,
    long_threshold: float = 0.60,
    short_threshold: float = 0.40,
    allow_short: bool = False,
    commission_bps: float = 5.0,
    slippage_bps: float = 2.0,
    initial_capital: float = 100000.0,
) -> tuple[pd.DataFrame, dict]:
    """Backtest next-open execution with daily exposure."""

    if not 0 <= short_threshold < long_threshold <= 1:
        raise ValueError("Invalid thresholds")

    if min(commission_bps, slippage_bps) < 0:
        raise ValueError("Invalid transaction costs")

    market = market.sort_index()
    probabilities = probabilities.sort_index()

    if not market.index.is_unique:
        raise ValueError("Duplicate market timestamps")

    if not probabilities.index.is_unique:
        raise ValueError("Duplicate prediction timestamps")

    if probabilities.empty:
        raise ValueError("No predictions")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probabilities")

    if not probabilities.between(0, 1).all():
        raise ValueError("Probabilities outside [0, 1]")

    if not np.isfinite(market["Open"]).all():
        raise ValueError("Invalid open prices")

    if (market["Open"] <= 0).any():
        raise ValueError("Non-positive open prices")

    p = probabilities.reindex(market.index)

    signal = pd.Series(
        np.nan,
        index=market.index,
        dtype=float,
    )

    signal.loc[p.notna()] = 0.0
    signal.loc[p >= long_threshold] = 1.0

    if allow_short:
        signal.loc[p <= short_threshold] = -1.0

    # Signal at close T, execution at open T+1.
    position = signal.shift(1)

    # Return from execution open to following open.
    asset_return = (
        market["Open"].shift(-1)
        / market["Open"]
        - 1
    )

    frame = pd.DataFrame({
        "probability": p.shift(1),
        "position": position,
        "asset_return": asset_return,
    })

    valid = frame["position"].notna()
    valid &= frame["asset_return"].notna()

    frame = frame.loc[valid].copy()

    if frame.empty:
        raise ValueError("No executable predictions")

    # Require uninterrupted daily execution coverage.
    locations = market.index.get_indexer(frame.index)

    if len(locations) > 1:
        if not np.all(np.diff(locations) == 1):
            raise ValueError("Missing daily prediction coverage")

    frame["turnover"] = (
        frame["position"]
        .diff()
        .abs()
        .fillna(abs(frame["position"].iloc[0]))
    )

    cost_rate = (
        commission_bps + slippage_bps
    ) / 10000

    frame["cost"] = frame["turnover"] * cost_rate

    frame["gross_return"] = (
        frame["position"] * frame["asset_return"]
    )

    frame["net_return"] = (
        (1 - frame["cost"])
        * (1 + frame["gross_return"])
        - 1
    )

    # Liquidate the final exposure at the terminal open.
    exit_cost = abs(frame["position"].iloc[-1]) * cost_rate

    last = frame.index[-1]

    frame.loc[last, "net_return"] = (
        (1 + frame.loc[last, "net_return"])
        * (1 - exit_cost)
        - 1
    )

    frame.loc[last, "turnover"] += abs(
        frame["position"].iloc[-1]
    )

    frame["equity"] = equity_curve(
        frame["net_return"], initial_capital
    )

    frame["drawdown"] = drawdown(
        frame["equity"], initial_capital
    )

    metrics = performance_metrics(
        frame["net_return"], initial_capital
    )

    metrics["turnover"] = float(
        frame["turnover"].sum()
    )

    metrics["market_exposure"] = float(
        frame["position"].abs().mean()
    )

    return frame, metrics
