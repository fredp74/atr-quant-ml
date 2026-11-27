"""Deterministic calibration-only signal policy selection."""

from dataclasses import asdict
from itertools import product

import numpy as np
import pandas as pd

from atr_quant_ml.signals import SignalPolicy

from .policy import run_policy_backtest


PARAMETERS = (
    "entry_threshold",
    "exit_threshold",
    "entry_confirmation",
    "exit_confirmation",
    "min_holding_period",
)


def generate_policy_grid(grid: dict) -> list[SignalPolicy]:
    """Generate a deterministic Cartesian policy grid."""

    if set(grid) != set(PARAMETERS):
        raise ValueError("Invalid grid parameters")

    if any(not grid[name] for name in PARAMETERS):
        raise ValueError("Empty parameter grid")

    policies = [
        SignalPolicy(**dict(zip(PARAMETERS, values)))
        for values in product(
            *(grid[name] for name in PARAMETERS)
        )
    ]

    if len(set(policies)) != len(policies):
        raise ValueError("Duplicate policy configurations")

    return policies


def is_finite_metric(value) -> bool:
    """Return whether a metric is a finite real number."""

    if isinstance(value, (bool, np.bool_)):
        return False

    if not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        return False

    return bool(np.isfinite(value))


def candidate_is_eligible(
    metrics: dict,
    baseline: dict,
    maximum_turnover_ratio: float = 0.50,
    minimum_exposure: float = 0.10,
    maximum_exposure: float = 0.90,
) -> bool:
    """Apply the predefined economic constraints."""

    keys = (
        "sharpe",
        "cagr",
        "max_drawdown",
        "turnover",
        "market_exposure",
    )

    if not all(
        is_finite_metric(metrics[key])
        and is_finite_metric(baseline[key])
        for key in keys
    ):
        return False

    return bool(
        metrics["turnover"]
        <= baseline["turnover"] * maximum_turnover_ratio

        and metrics["cagr"] > baseline["cagr"]

        and metrics["max_drawdown"]
        >= baseline["max_drawdown"]

        and minimum_exposure
        <= metrics["market_exposure"]
        <= maximum_exposure
    )


def select_policy(
    probabilities: pd.Series,
    asset_returns: pd.Series,
    candidates: list[SignalPolicy],
    baseline_policy: SignalPolicy | None = None,
    maximum_turnover_ratio: float = 0.50,
    minimum_exposure: float = 0.10,
    maximum_exposure: float = 0.90,
    commission_bps: float = 5.0,
    slippage_bps: float = 2.0,
    initial_capital: float = 100000.0,
) -> tuple[SignalPolicy, pd.DataFrame, dict]:
    """Select a policy using calibration observations only."""

    if not candidates:
        raise ValueError("No candidate policies")

    if not 0 <= maximum_turnover_ratio <= 1:
        raise ValueError("Invalid turnover ratio")

    if not 0 <= minimum_exposure <= maximum_exposure <= 1:
        raise ValueError("Invalid exposure constraints")

    if len(set(candidates)) != len(candidates):
        raise ValueError("Duplicate candidate policies")

    if baseline_policy is None:
        baseline_policy = SignalPolicy()

    execution = {
        "commission_bps": commission_bps,
        "slippage_bps": slippage_bps,
        "initial_capital": initial_capital,
        "liquidate_final": True,
    }

    _, baseline = run_policy_backtest(
        probabilities,
        asset_returns,
        baseline_policy,
        **execution,
    )

    rows = []

    for candidate_id, policy in enumerate(candidates):

        _, metrics = run_policy_backtest(
            probabilities,
            asset_returns,
            policy,
            **execution,
        )

        eligible = candidate_is_eligible(
            metrics,
            baseline,
            maximum_turnover_ratio,
            minimum_exposure,
            maximum_exposure,
        )

        rows.append({
            "candidate_id": candidate_id,
            **asdict(policy),
            **metrics,
            "eligible": eligible,
        })

    results = pd.DataFrame(rows)

    admissible = results.loc[
        results["eligible"]
    ].sort_values(
        [
            "sharpe",
            "cagr",
            "turnover",
            "candidate_id",
        ],
        ascending=[False, False, True, True],
    )

    if admissible.empty:

        selected = baseline_policy
        selected_id = None
        fallback = True

    else:

        selected_id = int(
            admissible.iloc[0]["candidate_id"]
        )

        selected = candidates[selected_id]
        fallback = False

    results["selected"] = False

    if selected_id is not None:

        results.loc[
            results["candidate_id"] == selected_id,
            "selected",
        ] = True

    diagnostics = {
        "candidate_count": len(candidates),
        "eligible_count": len(admissible),
        "selected_candidate_id": selected_id,
        "fallback": fallback,
        "calibration_observations": len(probabilities),
        "baseline_metrics": baseline,
        "selected_policy": asdict(selected),
    }

    return selected, results, diagnostics
