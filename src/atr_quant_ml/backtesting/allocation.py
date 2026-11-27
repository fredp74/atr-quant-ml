"""Dynamic passive market/cash allocation engine."""

import numpy as np
import pandas as pd

from atr_quant_ml.risk import (
    equity_curve,
    drawdown,
    performance_metrics,
)


def dynamic_passive_allocation(
    asset_returns: pd.Series,
    allocations: pd.Series,
    initial_capital: float = 100000.0,
    commission_bps: float = 5.0,
    slippage_bps: float = 2.0,
    liquidate_final: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Daily rebalanced market/cash portfolio.

    Allocations must be known before the corresponding
    asset return is realized.

    Cash earns zero yield. Trading costs follow the
    existing constant passive allocation convention.

    No automatic liquidation occurs when allocations
    change.
    """

    if not isinstance(asset_returns, pd.Series):
        raise TypeError("Expected asset return Series")

    if not isinstance(allocations, pd.Series):
        raise TypeError("Expected allocation Series")

    if asset_returns.empty:
        raise ValueError("Empty asset returns")

    if not asset_returns.index.equals(allocations.index):
        raise ValueError("Allocation dates do not match")

    if (
        asset_returns.index.hasnans
        or not asset_returns.index.is_unique
        or not asset_returns.index.is_monotonic_increasing
    ):
        raise ValueError("Invalid execution index")

    asset = asset_returns.astype(float)
    weights = allocations.astype(float)

    if not np.isfinite(asset).all():
        raise ValueError("Invalid asset returns")

    if (asset <= -1).any():
        raise ValueError("Invalid asset price change")

    if not np.isfinite(weights).all():
        raise ValueError("Invalid allocations")

    if not weights.between(0, 1).all():
        raise ValueError("Allocations outside [0, 1]")

    if not np.isfinite(initial_capital):
        raise ValueError("Invalid initial capital")

    if initial_capital <= 0:
        raise ValueError("Invalid initial capital")

    costs = np.asarray(
        [commission_bps, slippage_bps],
        dtype=float,
    )

    if (
        not np.isfinite(costs).all()
        or (costs < 0).any()
        or costs.sum() >= 10000
    ):
        raise ValueError("Invalid trading costs")

    if not isinstance(liquidate_final, bool):
        raise TypeError("Invalid liquidation flag")

    cost_rate = float(costs.sum() / 10000)

    frame = pd.DataFrame({
        "asset_return": asset,
        "position": weights,
    })

    drifted_weight = (
        weights * (1 + asset)
        / (1 + weights * asset)
    )

    previous_weight = (
        drifted_weight.shift(1).fillna(0.0)
    )

    frame["turnover"] = (
        weights - previous_weight
    ).abs()

    frame["cost"] = (
        frame["turnover"] * cost_rate
    )

    frame["gross_return"] = weights * asset

    frame["net_return"] = (
        (1 - frame["cost"])
        * (1 + frame["gross_return"])
        - 1
    )

    terminal_turnover = 0.0
    terminal_cost = 0.0

    if liquidate_final:

        terminal_turnover = float(
            drifted_weight.iloc[-1]
        )

        terminal_cost = (
            terminal_turnover * cost_rate
        )

        last = frame.index[-1]

        frame.loc[last, "net_return"] = (
            (1 + frame.loc[last, "net_return"])
            * (1 - terminal_cost)
            - 1
        )

        frame.loc[last, "turnover"] += (
            terminal_turnover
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

    metrics["market_exposure"] = float(
        weights.mean()
    )

    metrics["turnover"] = float(
        frame["turnover"].sum()
    )

    metrics["terminal_turnover"] = terminal_turnover
    metrics["terminal_cost"] = terminal_cost

    metrics["final_position"] = (
        0.0 if liquidate_final
        else float(drifted_weight.iloc[-1])
    )

    return frame, metrics


def walk_forward_allocations(
    folds: pd.Series,
    selections: pd.DataFrame,
    exposure_column: str = "calibration_selected_exposure",
) -> pd.Series:
    """Map calibration exposures to validation folds."""

    if not isinstance(folds, pd.Series):
        raise TypeError("Expected fold Series")

    if not isinstance(selections, pd.DataFrame):
        raise TypeError("Expected selection DataFrame")

    if folds.empty or selections.empty:
        raise ValueError("Empty walk-forward inputs")

    if (
        folds.index.hasnans
        or not folds.index.is_unique
        or not folds.index.is_monotonic_increasing
    ):
        raise ValueError("Invalid fold index")

    if (
        folds.isna().any()
        or not folds.is_monotonic_increasing
    ):
        raise ValueError("Invalid fold chronology")

    required = {
        "validation_fold",
        exposure_column,
    }

    if not required.issubset(selections.columns):
        raise ValueError("Missing selection columns")

    if selections["validation_fold"].isna().any():
        raise ValueError("Missing selection fold")

    if selections["validation_fold"].duplicated().any():
        raise ValueError("Duplicate selection folds")

    mapping = selections.set_index(
        "validation_fold"
    )[exposure_column].astype(float)

    if set(mapping.index) != set(folds.unique()):
        raise ValueError("Selection fold coverage mismatch")

    if not np.isfinite(mapping).all():
        raise ValueError("Invalid calibration exposure")

    if not mapping.between(0, 1).all():
        raise ValueError("Calibration exposure outside [0, 1]")

    result = folds.map(mapping).astype(float)

    if result.isna().any():
        raise ValueError("Missing fold allocation")

    return result.rename("allocation")
