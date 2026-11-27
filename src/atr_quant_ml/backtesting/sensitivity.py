"""Transaction cost sensitivity analysis."""

import numpy as np
import pandas as pd

from atr_quant_ml.risk.metrics import (
    drawdown,
    equity_curve,
    performance_metrics,
)


def reconstruct_returns(
    daily: pd.DataFrame,
    cost_bps: float,
    reference_cost_bps: float = 7.0,
) -> pd.Series:
    """Reprice historical positions with alternative costs."""

    required = {
        "gross_return",
        "turnover",
        "cost",
        "net_return",
    }

    missing = required.difference(daily.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if daily.empty:
        raise ValueError("Empty daily data")

    if not np.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("Invalid transaction cost")

    if not np.isfinite(reference_cost_bps) or reference_cost_bps <= 0:
        raise ValueError("Invalid reference cost")

    values = daily[list(required)].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite daily observations")

    reference_rate = reference_cost_bps / 10000.0
    rate = cost_bps / 10000.0

    gross = daily["gross_return"].astype(float)
    turnover = daily["turnover"].astype(float)

    entry_turnover = (
        daily["cost"].astype(float) / reference_rate
    )

    exit_turnover = turnover - entry_turnover

    if (entry_turnover < -1e-8).any():
        raise ValueError("Negative entry turnover")

    if (exit_turnover < -1e-8).any():
        raise ValueError("Inconsistent turnover accounting")

    entry_turnover = entry_turnover.clip(lower=0.0)
    exit_turnover = exit_turnover.clip(lower=0.0)

    entry_factor = 1.0 - entry_turnover * rate
    exit_factor = 1.0 - exit_turnover * rate

    if (entry_factor <= 0).any() or (exit_factor <= 0).any():
        raise ValueError("Transaction costs exhaust capital")

    if (gross <= -1.0).any():
        raise ValueError("Invalid gross return")

    result = (
        entry_factor
        * (1.0 + gross)
        * exit_factor
        - 1.0
    )

    result.name = "net_return"

    return result


def validate_reference(
    daily: pd.DataFrame,
    reference_cost_bps: float = 7.0,
    initial_capital: float = 100000.0,
) -> None:
    """Require exact historical accounting reproduction."""

    reconstructed = reconstruct_returns(
        daily,
        reference_cost_bps,
        reference_cost_bps,
    )

    np.testing.assert_allclose(
        reconstructed.to_numpy(),
        daily["net_return"].to_numpy(),
        rtol=1e-8,
        atol=1e-10,
        err_msg="Reference daily returns do not match",
    )

    if "equity" in daily.columns:
        equity = equity_curve(
            reconstructed,
            initial_capital,
        )

        np.testing.assert_allclose(
            equity.to_numpy(),
            daily["equity"].to_numpy(),
            rtol=1e-8,
            atol=1e-5,
            err_msg="Reference equity does not match",
        )


def evaluate_cost(
    daily: pd.DataFrame,
    cost_bps: float,
    reference_cost_bps: float = 7.0,
    initial_capital: float = 100000.0,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate one transaction cost scenario."""

    net = reconstruct_returns(
        daily,
        cost_bps,
        reference_cost_bps,
    )

    result = daily.copy()

    result["net_return"] = net

    result["cost"] = (
        daily["cost"]
        * cost_bps
        / reference_cost_bps
    )

    result["equity"] = equity_curve(
        net,
        initial_capital,
    )

    result["drawdown"] = drawdown(
        result["equity"],
        initial_capital,
    )

    result["return_drag"] = (
        result["gross_return"] - net
    )

    metrics = performance_metrics(
        net,
        initial_capital,
    )

    metrics["cost_bps"] = float(cost_bps)
    metrics["turnover"] = float(daily["turnover"].sum())

    metrics["market_exposure"] = float(
        daily["position"].abs().mean()
    )

    return result, metrics
