"""Reserved historical holdout evaluation.

ATR Quant ML | BUILD 014 | EXP007
AlgoTradingResearch.com
"""

import numpy as np
import pandas as pd

from atr_quant_ml.regimes.classification import (
    build_causal_market_frame,
)
from atr_quant_ml.regimes.trend import (
    classify_trend_regime,
)


def build_execution_frame(
    market: pd.DataFrame,
    probabilities: pd.Series,
    holdout_start: str,
) -> pd.DataFrame:
    """Align close signals with subsequent open returns."""

    boundary = pd.Timestamp(holdout_start)

    for index in (market.index, probabilities.index):
        if not isinstance(index, pd.DatetimeIndex):
            raise TypeError("DatetimeIndex required")

        if not index.is_unique:
            raise ValueError("Duplicate timestamps")

        if not index.is_monotonic_increasing:
            raise ValueError("Invalid chronology")

        if index.hasnans:
            raise ValueError("Missing timestamps")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities")

    if not probabilities.between(0, 1).all():
        raise ValueError("Invalid probabilities")

    opens = market["Open"].astype(float)

    if not np.isfinite(opens).all() or (opens <= 0).any():
        raise ValueError("Invalid open prices")

    if not probabilities.index.isin(market.index).all():
        raise ValueError("Prediction calendar mismatch")

    dates = pd.Series(market.index, index=market.index)

    returns = (opens.shift(-1) / opens - 1).dropna()

    causal = build_causal_market_frame(
        returns,
        information_lag=2,
    )

    trend = classify_trend_regime(
        causal["market_index"],
        moving_average_window=200,
        neutral_band=0.02,
    )

    frame = pd.DataFrame({
        "source_date": dates.shift(1),
        "return_end": dates.shift(-1),
        "probability": probabilities.reindex(
            market.index
        ).shift(1),
        "asset_return": returns,
        "trend_regime": trend["trend_regime"],
    })

    eligible = (
        frame["source_date"].ge(boundary)
        & frame["return_end"].notna()
    )

    frame = frame.loc[eligible].copy()

    if frame.empty:
        raise ValueError("Empty holdout execution frame")

    if frame["probability"].isna().any():
        raise ValueError("Missing holdout prediction coverage")

    if not (frame["source_date"] < frame.index).all():
        raise ValueError("Invalid signal alignment")

    if not (frame["return_end"] > frame.index).all():
        raise ValueError("Invalid return alignment")

    locations = market.index.get_indexer(frame.index)

    if not np.all(np.diff(locations) == 1):
        raise ValueError("Interrupted execution calendar")

    return frame


def frozen_trend_allocation(
    regimes: pd.Series,
) -> pd.Series:
    """Apply the frozen A04_balanced allocation."""

    mapping = {
        "bull": 1.0,
        "sideways": 0.50,
        "bear": 0.25,
        "unknown": 0.0,
    }

    if not regimes.isin(mapping).all():
        raise ValueError("Invalid trend regime")

    return regimes.map(mapping).astype(float).rename(
        "A06_frozen"
    )


def evaluate_portfolios(frame, matched_exposure, execution):
    """Evaluate the eight frozen EXP007 portfolios."""

    from atr_quant_ml.signals import SignalPolicy
    from atr_quant_ml.backtesting.policy import run_policy_backtest
    from atr_quant_ml.backtesting.allocation import (
        dynamic_passive_allocation,
    )

    returns = frame["asset_return"]
    p = frame["probability"]

    policies = {
        "exp003_baseline": SignalPolicy(
            entry_threshold=0.60,
            exit_threshold=None,
            entry_confirmation=1,
            exit_confirmation=1,
            min_holding_period=1,
        ),
        "exp004": SignalPolicy(
            entry_threshold=0.60,
            exit_threshold=None,
            entry_confirmation=2,
            exit_confirmation=2,
            min_holding_period=21,
        ),
    }

    daily = {}
    metrics = []

    for name, policy in policies.items():
        result, summary = run_policy_backtest(
            p,
            returns,
            policy=policy,
            **execution,
        )

        daily[name] = result
        metrics.append({"strategy": name, **summary})

    allocations = {
        "A06_frozen": frozen_trend_allocation(
            frame["trend_regime"]
        ),
        "buy_and_hold": 1.0,
        "passive_25": 0.25,
        "passive_50": 0.50,
        "passive_75": 0.75,
        "development_exposure_matched": matched_exposure,
    }

    for name, weights in allocations.items():

        if np.isscalar(weights):
            weights = pd.Series(
                weights, index=frame.index, dtype=float
            )

        result, summary = dynamic_passive_allocation(
            returns,
            weights,
            **execution,
        )

        daily[name] = result
        metrics.append({"strategy": name, **summary})

    for name, result in daily.items():
        if not result.index.equals(frame.index):
            raise ValueError(f"Execution mismatch: {name}")

        if not np.isfinite(result["net_return"]).all():
            raise ValueError(f"Invalid net returns: {name}")

    paired = pd.DataFrame({
        name: result["net_return"]
        for name, result in daily.items()
    })

    return daily, pd.DataFrame(metrics), paired


def evaluate_inference(paired, config):
    """Seven pre-specified Sharpe comparisons."""

    from atr_quant_ml.risk.portfolio_inference import (
        METRICS,
        bootstrap_portfolios,
        summarize_distribution,
        holm_adjust,
    )

    primary = config["primary_strategy"]
    benchmarks = config["benchmarks"]

    if len(benchmarks) != 7:
        raise ValueError("Unexpected hypothesis family")

    names = [primary, *benchmarks]

    observed, distribution = bootstrap_portfolios(
        paired[names].to_numpy(dtype=float),
        method=config["method"],
        block_size=config["block_size"],
        replications=config["replications"],
        seed=config["seed"],
        periods_per_year=config["periods_per_year"],
    )

    metric_idx = METRICS.index(
        config["primary_metric"]
    )

    rows = []

    for i, benchmark in enumerate(benchmarks):
        summary = summarize_distribution(
            observed[i, metric_idx],
            distribution[:, i, metric_idx],
            confidence_level=config["confidence_level"],
        )

        rows.append({
            "strategy": primary,
            "benchmark": benchmark,
            "metric": config["primary_metric"],
            **summary,
        })

    result = pd.DataFrame(rows)

    adjustment_input = result["p_value"].where(
        result["testable"], 1.0
    )

    result["p_holm"] = holm_adjust(
        adjustment_input.to_numpy()
    )

    result["reject_null"] = (
        result["testable"]
        & result["p_holm"].lt(
            config["significance_level"]
        )
    )

    result["superiority"] = (
        result["reject_null"]
        & result["observed"].gt(0)
    )

    result["underperformance"] = (
        result["reject_null"]
        & result["observed"].lt(0)
    )

    return result
