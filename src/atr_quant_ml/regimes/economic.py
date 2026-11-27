"""Conditional economic performance metrics.

ATR Quant ML
BUILD 012 - EXP005
AlgoTradingResearch.com
"""

import numpy as np
import pandas as pd

from atr_quant_ml.regimes.economic_data import STRATEGIES


REQUIRED_COLUMNS = (
    "net_return",
    "gross_return",
    "asset_return",
    "position",
    "turnover",
    "regular_turnover",
    "terminal_turnover",
    "cost",
    "terminal_cost",
    "total_cost_rate",
    "gross_log_return",
    "net_log_return",
    "log_cost_drag",
)


def _validate_frame(frame):

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected DataFrame")

    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("Expected DatetimeIndex")

    if frame.index.hasnans:
        raise ValueError("Missing execution dates")

    if not frame.index.is_unique:
        raise ValueError("Duplicate execution dates")

    if not frame.index.is_monotonic_increasing:
        raise ValueError("Unsorted execution dates")

    if not frame.columns.is_unique:
        raise ValueError("Duplicate columns")

    if not set(REQUIRED_COLUMNS).issubset(frame.columns):
        raise ValueError("Missing economic columns")

    values = frame[list(REQUIRED_COLUMNS)].to_numpy(
        dtype=float
    )

    if not np.isfinite(values).all():
        raise ValueError("Non-finite economic values")

    for column in [
        "net_return",
        "gross_return",
        "asset_return",
    ]:
        if frame[column].le(-1).any():
            raise ValueError("Invalid returns")

    if not frame["position"].between(0, 1).all():
        raise ValueError("Invalid market exposure")

    for column in [
        "turnover",
        "regular_turnover",
        "terminal_turnover",
        "cost",
        "terminal_cost",
        "total_cost_rate",
        "log_cost_drag",
    ]:
        if frame[column].lt(0).any():
            raise ValueError("Negative accounting value")

    for column in ["cost", "terminal_cost"]:
        if frame[column].ge(1).any():
            raise ValueError("Invalid cost rate")

    identities = [
        (
            frame["turnover"],
            frame["regular_turnover"]
            + frame["terminal_turnover"],
        ),
        (
            frame["total_cost_rate"],
            frame["cost"] + frame["terminal_cost"],
        ),
        (
            frame["gross_return"],
            frame["position"] * frame["asset_return"],
        ),
        (
            frame["gross_log_return"],
            np.log1p(frame["gross_return"]),
        ),
        (
            frame["net_log_return"],
            np.log1p(frame["net_return"]),
        ),
        (
            frame["log_cost_drag"],
            -np.log1p(-frame["cost"])
            -np.log1p(-frame["terminal_cost"]),
        ),
        (
            frame["net_log_return"],
            frame["gross_log_return"]
            - frame["log_cost_drag"],
        ),
    ]

    for actual, expected in identities:

        if not np.allclose(
            actual,
            expected,
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError("Accounting identity mismatch")


def _validate_parameters(
    periods_per_year,
    risk_free_rate,
    ddof,
):

    if (
        isinstance(periods_per_year, bool)
        or not isinstance(periods_per_year, (int, np.integer))
        or periods_per_year < 1
    ):
        raise ValueError("Invalid annualization periods")

    if (
        not np.isfinite(risk_free_rate)
        or risk_free_rate <= -1
    ):
        raise ValueError("Invalid risk-free rate")

    if (
        isinstance(ddof, bool)
        or not isinstance(ddof, (int, np.integer))
        or ddof not in (0, 1)
    ):
        raise ValueError("Invalid ddof")


def conditional_performance(
    frame,
    periods_per_year=252,
    risk_free_rate=0.0,
    ddof=0,
):
    """Describe returns conditional on a fixed sample.

    Annualized conditional statistics do not describe
    a continuously investable portfolio.
    """

    _validate_frame(frame)

    _validate_parameters(
        periods_per_year,
        risk_free_rate,
        ddof,
    )

    n = len(frame)

    returns = frame["net_return"].to_numpy(dtype=float)

    positive = returns[returns > 0]
    negative = returns[returns < 0]

    result = {
        "observations": n,
        "positive_days": len(positive),
        "negative_days": len(negative),
        "flat_days": int((returns == 0).sum()),
        "invested_days": int(frame["position"].gt(0).sum()),
        "mean_daily_return": np.nan,
        "median_daily_return": np.nan,
        "mean_daily_gross_return": np.nan,
        "mean_daily_asset_return": np.nan,
        "daily_volatility": np.nan,
        "conditional_annualized_mean": np.nan,
        "conditional_annualized_volatility": np.nan,
        "conditional_sharpe": np.nan,
        "positive_day_ratio": np.nan,
        "negative_day_ratio": np.nan,
        "profit_factor": np.nan,
        "best_day": np.nan,
        "worst_day": np.nan,
        "market_exposure": np.nan,
        "invested_day_ratio": np.nan,
        "turnover": float(frame["turnover"].sum()),
        "regular_turnover": float(
            frame["regular_turnover"].sum()
        ),
        "terminal_turnover": float(
            frame["terminal_turnover"].sum()
        ),
        "regular_cost": float(frame["cost"].sum()),
        "terminal_cost": float(
            frame["terminal_cost"].sum()
        ),
        "total_cost_rate": float(
            frame["total_cost_rate"].sum()
        ),
        "gross_log_return": float(
            frame["gross_log_return"].sum()
        ),
        "log_cost_drag": float(
            frame["log_cost_drag"].sum()
        ),
        "net_log_return": float(
            frame["net_log_return"].sum()
        ),
    }

    if n == 0:
        return result

    mean = float(returns.mean())

    volatility = (
        float(returns.std(ddof=ddof))
        if n > ddof
        else np.nan
    )

    daily_rf = np.expm1(
        np.log1p(risk_free_rate) / periods_per_year
    )

    sharpe = (
        (mean - daily_rf)
        / volatility
        * np.sqrt(periods_per_year)
        if np.isfinite(volatility) and volatility > 0
        else np.nan
    )

    loss = -negative.sum()

    profit_factor = (
        positive.sum() / loss
        if loss > 0
        else np.nan
    )

    result.update({
        "mean_daily_return": mean,
        "median_daily_return": float(np.median(returns)),
        "mean_daily_gross_return": float(
            frame["gross_return"].mean()
        ),
        "mean_daily_asset_return": float(
            frame["asset_return"].mean()
        ),
        "daily_volatility": volatility,
        "conditional_annualized_mean": (
            mean * periods_per_year
        ),
        "conditional_annualized_volatility": (
            volatility * np.sqrt(periods_per_year)
        ),
        "conditional_sharpe": sharpe,
        "positive_day_ratio": len(positive) / n,
        "negative_day_ratio": len(negative) / n,
        "profit_factor": profit_factor,
        "best_day": float(returns.max()),
        "worst_day": float(returns.min()),
        "market_exposure": float(frame["position"].mean()),
        "invested_day_ratio": result["invested_days"] / n,
    })

    return result


def evaluate_economic_models(
    strategies,
    models=STRATEGIES,
    periods_per_year=252,
    risk_free_rate=0.0,
    ddof=0,
):
    """Evaluate strategies on identical execution dates."""

    models = tuple(models)

    if not models or len(set(models)) != len(models):
        raise ValueError("Invalid strategy selection")

    if not set(models).issubset(strategies):
        raise ValueError("Missing strategies")

    reference = strategies[models[0]]

    _validate_frame(reference)

    rows = []

    for model in models:

        frame = strategies[model]

        _validate_frame(frame)

        if not frame.index.equals(reference.index):
            raise ValueError("Strategy calendar mismatch")

        if not np.allclose(
            frame["asset_return"],
            reference["asset_return"],
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError("Asset return mismatch")

        metrics = conditional_performance(
            frame,
            periods_per_year=periods_per_year,
            risk_free_rate=risk_free_rate,
            ddof=ddof,
        )

        rows.append({
            "strategy": model,
            **metrics,
        })

    return pd.DataFrame(rows)


def evaluate_economic_regimes(
    strategies,
    regimes,
    states,
    minimum_observations=100,
    models=STRATEGIES,
    periods_per_year=252,
    risk_free_rate=0.0,
    ddof=0,
):
    """Evaluate all predefined states without recalculation."""

    models = tuple(models)
    states = tuple(states)

    if not isinstance(regimes, pd.Series):
        raise TypeError("Expected regime Series")

    if not states or len(set(states)) != len(states):
        raise ValueError("Invalid regime states")

    if regimes.empty or regimes.isna().any():
        raise ValueError("Missing regime observations")

    if not regimes.isin(states).all():
        raise ValueError("Unexpected regime states")

    if (
        isinstance(minimum_observations, bool)
        or not isinstance(
            minimum_observations, (int, np.integer)
        )
        or minimum_observations < 1
    ):
        raise ValueError("Invalid minimum observations")

    evaluate_economic_models(
        strategies,
        models=models,
        periods_per_year=periods_per_year,
        risk_free_rate=risk_free_rate,
        ddof=ddof,
    )

    for model in models:
        if not strategies[model].index.equals(regimes.index):
            raise ValueError("Regime calendar mismatch")

    starts = (
        regimes.ne(regimes.shift())
        .fillna(True)
        .astype(bool)
    )

    tables = []

    for state in states:

        mask = regimes.eq(state).astype(bool)

        subset = {
            model: strategies[model].loc[mask]
            for model in models
        }

        table = evaluate_economic_models(
            subset,
            models=models,
            periods_per_year=periods_per_year,
            risk_free_rate=risk_free_rate,
            ddof=ddof,
        )

        observations = int(mask.sum())

        table.insert(0, "dimension", regimes.name)
        table.insert(1, "regime", state)

        table["episodes"] = int((starts & mask).sum())
        table["observed"] = observations > 0

        table["minimum_sample_met"] = (
            observations >= minimum_observations
        )

        table["eligible_for_comparison"] = (
            table["minimum_sample_met"]
        )

        tables.append(table)

    return pd.concat(tables, ignore_index=True)
