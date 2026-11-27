"""Walk-forward fractional portfolio allocation.

ATR Quant ML
BUILD 013 - EXP006
AlgoTradingResearch.com
"""

import numpy as np
import pandas as pd

from .allocation import dynamic_passive_allocation
from .risk_allocation import (
    estimate_causal_volatility,
    volatility_target_allocations,
)


def build_candidates(
    dataset: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    """Construct causal candidate allocation paths."""

    p = dataset["probability"].astype(float)

    if (
        dataset.empty
        or dataset.index.hasnans
        or not dataset.index.is_unique
        or not dataset.index.is_monotonic_increasing
    ):
        raise ValueError("Invalid dataset chronology")

    if not np.isfinite(p).all():
        raise ValueError("Invalid probabilities")

    if not p.between(0, 1).all():
        raise ValueError("Probabilities outside [0, 1]")

    risk = config["risk"]
    grid = config["candidates"]

    volatility = estimate_causal_volatility(
        dataset["asset_return"],
        rolling_window=risk["rolling_window"],
        information_lag=config["data"]["information_lag"],
    )

    candidates = {}

    for sensitivity in grid["probability_sensitivities"]:
        candidates[f"A01_s{sensitivity}"] = (
            0.5 + sensitivity * (p - 0.5)
        ).clip(0, 1)

    for threshold in grid["probability_thresholds"]:
        candidates[f"A02_p{threshold:.2f}"] = pd.Series(
            np.select(
                [p >= threshold, p >= 0.50],
                [1.0, 0.50],
                default=0.0,
            ),
            index=p.index,
        )

    for target in risk["target_volatilities"]:
        candidates[f"A03_v{target:.2f}"] = (
            volatility_target_allocations(
                pd.Series(1.0, index=p.index),
                volatility,
                target_volatility=target,
                volatility_floor=risk["volatility_floor"],
            )
        )

    trend = dataset["trend_regime"]

    if not trend.isin(
        ["bull", "sideways", "bear", "unknown"]
    ).all():
        raise ValueError("Invalid trend regime")

    for name, profile in grid["regime_profiles"].items():
        mapping = dict(
            zip(["bull", "sideways", "bear"], profile)
        )
        mapping["unknown"] = 0.0

        candidates[f"A04_{name}"] = (
            trend.map(mapping).astype(float)
        )

    for sensitivity in grid["probability_sensitivities"]:
        signal = (
            0.5 + sensitivity * (p - 0.5)
        ).clip(0, 1)

        for target in risk["target_volatilities"]:
            multiplier = volatility_target_allocations(
                pd.Series(1.0, index=p.index),
                volatility,
                target_volatility=target,
                volatility_floor=risk["volatility_floor"],
            )

            candidates[
                f"A05_s{sensitivity}_v{target:.2f}"
            ] = signal * multiplier

    result = pd.DataFrame(candidates, index=p.index)

    if result.shape[1] != grid["expected_candidates"]:
        raise ValueError("Unexpected candidate count")

    values = result.to_numpy(dtype=float)

    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
    ):
        raise ValueError("Invalid candidate allocations")

    return result


def execution_settings(config):
    portfolio = config["portfolio"]

    return {
        "initial_capital": portfolio["initial_capital"],
        "commission_bps": portfolio["commission_bps"],
        "slippage_bps": portfolio["slippage_bps"],
        "liquidate_final": portfolio["liquidate_final"],
    }


def select_allocation(
    returns: pd.Series,
    candidates: pd.DataFrame,
    config: dict,
):
    """Rank candidates on calibration observations only."""

    if not returns.index.equals(candidates.index):
        raise ValueError("Calibration index mismatch")

    settings = config["selection"]
    execution = execution_settings(config)

    rows = []

    for candidate_id in candidates.columns:
        _, metrics = dynamic_passive_allocation(
            returns,
            candidates[candidate_id],
            **execution,
        )

        sharpe = metrics["sharpe"]
        exposure = metrics["market_exposure"]

        eligible = (
            sharpe is not None
            and np.isfinite(sharpe)
            and settings["minimum_mean_exposure"]
            <= exposure
            <= settings["maximum_mean_exposure"]
        )

        rows.append({
            "candidate_id": candidate_id,
            **metrics,
            "eligible": bool(eligible),
        })

    scores = pd.DataFrame(rows)

    admissible = scores.loc[
        scores["eligible"]
    ].sort_values(
        ["sharpe", "turnover", "candidate_id"],
        ascending=[False, True, True],
    )

    selected = (
        None if admissible.empty
        else admissible.iloc[0]["candidate_id"]
    )

    scores["selected"] = (
        scores["candidate_id"].eq(selected)
    )

    return selected, scores


def run_portfolio_walk_forward(
    dataset: pd.DataFrame,
    config: dict,
):
    """Select allocations on past data and execute continuously."""

    settings = config["data"]
    folds = settings["validation_folds"]
    gap = settings["calibration_return_gap"]

    if type(gap) is not int or gap < 2:
        raise ValueError("Insufficient calibration gap")

    fold_series = dataset["fold"]

    if (
        fold_series.isna().any()
        or not fold_series.is_monotonic_increasing
        or list(fold_series.unique()) != [1, *folds]
    ):
        raise ValueError("Invalid fold chronology")

    candidates = build_candidates(dataset, config)

    allocations = []
    selections = []
    score_tables = []

    for fold in folds:
        locations = np.flatnonzero(
            fold_series.to_numpy() == fold
        )

        start = int(locations[0])
        end = int(locations[-1]) + 1
        calibration_end = start - gap

        if calibration_end < 2:
            raise ValueError("Insufficient calibration data")

        calibration = dataset.iloc[:calibration_end]
        validation = dataset.iloc[start:end]

        selected, scores = select_allocation(
            calibration["asset_return"],
            candidates.iloc[:calibration_end],
            config,
        )

        scores.insert(0, "validation_fold", fold)
        score_tables.append(scores)

        if selected is None:
            weights = pd.Series(
                config["selection"]["fallback_allocation"],
                index=validation.index,
            )
        else:
            weights = candidates[selected].iloc[start:end]

        allocations.append(weights)

        selections.append({
            "validation_fold": fold,
            "selected_candidate_id": selected,
            "fallback": selected is None,
            "calibration_start": calibration.index[0],
            "calibration_end": calibration.index[-1],
            "calibration_observations": len(calibration),
            "validation_start": validation.index[0],
            "validation_end": validation.index[-1],
            "validation_observations": len(validation),
            "excluded_returns": gap,
            "candidate_count": len(scores),
            "eligible_count": int(scores["eligible"].sum()),
        })

    weights = pd.concat(allocations).rename("allocation")

    validation = dataset.loc[
        dataset["fold"].isin(folds)
    ]

    if not weights.index.equals(validation.index):
        raise ValueError("Invalid validation coverage")

    daily, metrics = dynamic_passive_allocation(
        validation["asset_return"],
        weights,
        **execution_settings(config),
    )

    daily["fold"] = validation["fold"]
    daily["probability"] = validation["probability"]

    return {
        "daily": daily,
        "metrics": metrics,
        "selections": pd.DataFrame(selections),
        "calibration_scores": pd.concat(
            score_tables, ignore_index=True
        ),
        "candidate_allocations": candidates,
    }
