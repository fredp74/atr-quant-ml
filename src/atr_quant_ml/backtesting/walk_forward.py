"""Continuous calibration-only walk-forward policy research."""

from dataclasses import asdict

import numpy as np
import pandas as pd

from atr_quant_ml.signals import (
    SignalPolicy,
    PortfolioState,
    apply_policy_segment,
)

from .optimization import select_policy
from .policy import backtest_positions


def run_walk_forward(
    dataset: pd.DataFrame,
    candidates: list[SignalPolicy],
    validation_folds: list[int],
    baseline_policy: SignalPolicy | None = None,
    calibration_return_gap: int = 1,
    maximum_turnover_ratio: float = 0.50,
    minimum_exposure: float = 0.10,
    maximum_exposure: float = 0.90,
    commission_bps: float = 5.0,
    slippage_bps: float = 2.0,
    initial_capital: float = 100000.0,
) -> dict:
    """Run expanding calibration and continuous validation."""

    if baseline_policy is None:
        baseline_policy = SignalPolicy()

    required = {
        "fold",
        "probability",
        "asset_return",
    }

    if not required.issubset(dataset.columns):
        raise ValueError("Missing research columns")

    if (
        dataset.empty
        or dataset.index.hasnans
        or not dataset.index.is_unique
        or not dataset.index.is_monotonic_increasing
    ):
        raise ValueError("Invalid research chronology")

    if (
        dataset["fold"].isna().any()
        or not dataset["fold"].is_monotonic_increasing
    ):
        raise ValueError("Invalid fold chronology")

    if (
        isinstance(calibration_return_gap, bool)
        or not isinstance(calibration_return_gap, int)
        or calibration_return_gap < 1
    ):
        raise ValueError("Invalid calibration return gap")

    available_folds = list(
        dataset["fold"].unique()
    )

    if (
        not validation_folds
        or validation_folds != available_folds[1:]
    ):
        raise ValueError(
            "Validation folds must follow initial calibration"
        )

    probabilities = dataset["probability"].to_numpy(dtype=float)
    returns = dataset["asset_return"].to_numpy(dtype=float)

    if (
        not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError("Invalid research probabilities")

    if (
        not np.isfinite(returns).all()
        or (returns <= -1).any()
    ):
        raise ValueError("Invalid research returns")

    state = PortfolioState()
    baseline_state = PortfolioState()

    validation_parts = []
    baseline_parts = []
    calibration_parts = []
    selections = []

    execution = {
        "commission_bps": commission_bps,
        "slippage_bps": slippage_bps,
        "initial_capital": initial_capital,
    }

    for fold in validation_folds:

        locations = np.flatnonzero(
            dataset["fold"].to_numpy() == fold
        )

        start = int(locations[0])
        end = int(locations[-1]) + 1

        calibration_end = (
            start - calibration_return_gap
        )

        if calibration_end < 2:
            raise ValueError(
                "Insufficient calibration observations"
            )

        calibration = dataset.iloc[
            :calibration_end
        ]

        history = dataset.iloc[:start]
        validation = dataset.iloc[start:end]

        selected, scores, diagnostics = select_policy(
            calibration["probability"],
            calibration["asset_return"],
            candidates,
            baseline_policy=baseline_policy,
            maximum_turnover_ratio=maximum_turnover_ratio,
            minimum_exposure=minimum_exposure,
            maximum_exposure=maximum_exposure,
            **execution,
        )

        scores = scores.copy()
        scores.insert(0, "validation_fold", fold)

        calibration_parts.append(scores)

        initial_state = state

        segment, state = apply_policy_segment(
            history["probability"],
            validation["probability"],
            selected,
            state,
        )

        baseline_segment, baseline_state = (
            apply_policy_segment(
                history["probability"],
                validation["probability"],
                baseline_policy,
                baseline_state,
            )
        )

        segment["fold"] = fold
        baseline_segment["fold"] = fold

        validation_parts.append(segment)
        baseline_parts.append(baseline_segment)

        selections.append({
            "validation_fold": int(fold),
            "calibration_start": str(calibration.index[0]),
            "calibration_end": str(calibration.index[-1]),
            "calibration_observations": len(calibration),
            "validation_start": str(validation.index[0]),
            "validation_end": str(validation.index[-1]),
            "validation_observations": len(validation),
            "excluded_returns": calibration_return_gap,
            "candidate_count": diagnostics["candidate_count"],
            "eligible_count": diagnostics["eligible_count"],
            "fallback": diagnostics["fallback"],
            "selected_candidate_id": diagnostics[
                "selected_candidate_id"
            ],
            "initial_position": initial_state.position,
            "initial_holding_age": initial_state.holding_age,
            "final_position": state.position,
            "final_holding_age": state.holding_age,
            **asdict(selected),
        })

    signals = pd.concat(validation_parts)
    baseline_signals = pd.concat(baseline_parts)

    expected_index = dataset.loc[
        dataset["fold"].isin(validation_folds)
    ].index

    if not signals.index.equals(expected_index):
        raise ValueError("Invalid validation coverage")

    if not baseline_signals.index.equals(expected_index):
        raise ValueError("Invalid baseline coverage")

    asset_returns = dataset.loc[
        expected_index, "asset_return"
    ]

    optimized, optimized_metrics = backtest_positions(
        asset_returns,
        signals["position"],
        liquidate_final=True,
        **execution,
    )

    baseline, baseline_metrics = backtest_positions(
        asset_returns,
        baseline_signals["position"],
        liquidate_final=True,
        **execution,
    )

    for column in [
        "probability",
        "raw_signal",
        "confirmed_signal",
        "fold",
    ]:

        optimized[column] = signals[column]
        baseline[column] = baseline_signals[column]

    selection_frame = pd.DataFrame(selections)

    selection_frame = selection_frame.astype({
        "selected_candidate_id": "Int64",
        "exit_threshold": "Float64",
        "fallback": "bool",
    })

    return {
        "optimized_daily": optimized,
        "baseline_daily": baseline,
        "optimized_metrics": optimized_metrics,
        "baseline_metrics": baseline_metrics,
        "selections": selection_frame,
        "calibration_scores": pd.concat(
            calibration_parts,
            ignore_index=True,
        ),
    }
