"""Return and variance attribution by market regime."""

import numpy as np
import pandas as pd

from atr_quant_ml.regimes.economic import (
    _validate_frame,
    evaluate_economic_regimes,
)

from atr_quant_ml.regimes.economic_data import STRATEGIES


ADDITIVE_COLUMNS = (
    "observations",
    "positive_days",
    "negative_days",
    "flat_days",
    "invested_days",
    "turnover",
    "regular_turnover",
    "terminal_turnover",
    "regular_cost",
    "terminal_cost",
    "total_cost_rate",
    "gross_log_return",
    "log_cost_drag",
    "net_log_return",
)


def attribute_economic_regimes(
    strategies,
    regimes,
    states,
    minimum_observations=100,
    models=STRATEGIES,
    periods_per_year=252,
    risk_free_rate=0.0,
):
    """Attribute realized returns and population variance.

    Regime labels must partition the original chronology.
    No positions or costs are recalculated.
    """

    models = tuple(models)
    states = tuple(states)

    table = evaluate_economic_regimes(
        strategies,
        regimes,
        states,
        minimum_observations=minimum_observations,
        models=models,
        periods_per_year=periods_per_year,
        risk_free_rate=risk_free_rate,
        ddof=0,
    )

    n = len(regimes)

    table["observation_weight"] = (
        table["observations"] / n
    )

    table["arithmetic_return_contribution"] = 0.0
    table["exposure_contribution"] = 0.0

    table["within_regime_variance"] = 0.0
    table["between_regime_variance"] = 0.0
    table["total_variance_contribution"] = 0.0
    table["annualized_variance_contribution"] = 0.0

    table["variance_share"] = np.nan

    table["log_growth_contribution"] = (
        table["net_log_return"]
    )

    for model in models:

        frame = strategies[model]

        returns = frame["net_return"].to_numpy(dtype=float)

        mean = returns.mean()
        variance = returns.var(ddof=0)

        selected = table["strategy"].eq(model)

        observed = (
            selected & table["observations"].gt(0)
        )

        weight = table.loc[
            observed, "observation_weight"
        ]

        conditional_mean = table.loc[
            observed, "mean_daily_return"
        ]

        conditional_vol = table.loc[
            observed, "daily_volatility"
        ]

        table.loc[
            observed, "arithmetic_return_contribution"
        ] = weight * conditional_mean

        table.loc[
            observed, "exposure_contribution"
        ] = weight * table.loc[
            observed, "market_exposure"
        ]

        table.loc[
            observed, "within_regime_variance"
        ] = weight * conditional_vol.pow(2)

        table.loc[
            observed, "between_regime_variance"
        ] = weight * (conditional_mean - mean).pow(2)

        total = (
            table.loc[selected, "within_regime_variance"]
            + table.loc[selected, "between_regime_variance"]
        )

        table.loc[
            selected, "total_variance_contribution"
        ] = total

        table.loc[
            selected, "annualized_variance_contribution"
        ] = total * periods_per_year

        if variance > 0:

            table.loc[
                selected, "variance_share"
            ] = total / variance

        subset = table.loc[selected]

        np.testing.assert_allclose(
            subset["observation_weight"].sum(),
            1.0,
            rtol=0,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            subset["arithmetic_return_contribution"].sum(),
            mean,
            rtol=0,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            subset["exposure_contribution"].sum(),
            frame["position"].mean(),
            rtol=0,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            subset["total_variance_contribution"].sum(),
            variance,
            rtol=0,
            atol=1e-12,
        )

        if variance > 0:

            np.testing.assert_allclose(
                subset["variance_share"].sum(),
                1.0,
                rtol=0,
                atol=1e-10,
            )

        expected = {
            "observations": len(frame),
            "positive_days": int(frame["net_return"].gt(0).sum()),
            "negative_days": int(frame["net_return"].lt(0).sum()),
            "flat_days": int(frame["net_return"].eq(0).sum()),
            "invested_days": int(frame["position"].gt(0).sum()),
            "turnover": frame["turnover"].sum(),
            "regular_turnover": frame["regular_turnover"].sum(),
            "terminal_turnover": frame["terminal_turnover"].sum(),
            "regular_cost": frame["cost"].sum(),
            "terminal_cost": frame["terminal_cost"].sum(),
            "total_cost_rate": frame["total_cost_rate"].sum(),
            "gross_log_return": frame["gross_log_return"].sum(),
            "log_cost_drag": frame["log_cost_drag"].sum(),
            "net_log_return": frame["net_log_return"].sum(),
        }

        for column in ADDITIVE_COLUMNS:

            np.testing.assert_allclose(
                subset[column].sum(),
                expected[column],
                rtol=0,
                atol=1e-10,
                err_msg=f"{model}: {column}",
            )

    return table


def paired_log_attribution(
    strategy,
    benchmark,
    regimes,
    states,
):
    """Decompose strategy-minus-benchmark log growth."""

    _validate_frame(strategy)
    _validate_frame(benchmark)

    if not strategy.index.equals(benchmark.index):
        raise ValueError("Paired calendar mismatch")

    if not isinstance(regimes, pd.Series):
        raise TypeError("Expected regime Series")

    if not strategy.index.equals(regimes.index):
        raise ValueError("Regime calendar mismatch")

    states = tuple(states)

    if not states or len(set(states)) != len(states):
        raise ValueError("Invalid regime states")

    if regimes.empty or regimes.isna().any():
        raise ValueError("Missing regimes")

    if not regimes.isin(states).all():
        raise ValueError("Unexpected regimes")

    if not np.allclose(
        strategy["asset_return"],
        benchmark["asset_return"],
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("Asset return mismatch")

    rows = []

    for state in states:

        mask = regimes.eq(state).astype(bool)

        active = strategy.loc[mask]
        passive = benchmark.loc[mask]

        n = len(active)

        gross_delta = float(
            active["gross_log_return"].sum()
            - passive["gross_log_return"].sum()
        )

        cost_saving = float(
            passive["log_cost_drag"].sum()
            - active["log_cost_drag"].sum()
        )

        net_delta = float(
            active["net_log_return"].sum()
            - passive["net_log_return"].sum()
        )

        np.testing.assert_allclose(
            net_delta,
            gross_delta + cost_saving,
            rtol=0,
            atol=1e-10,
        )

        difference = (
            active["net_return"]
            - passive["net_return"]
        )

        rows.append({
            "dimension": regimes.name,
            "regime": state,
            "observations": n,
            "gross_log_return_delta": gross_delta,
            "log_cost_saving": cost_saving,
            "net_log_return_delta": net_delta,
            "mean_daily_return_delta": (
                float(difference.mean())
                if n else np.nan
            ),
            "exposure_delta": (
                float(
                    active["position"].mean()
                    - passive["position"].mean()
                )
                if n else np.nan
            ),
            "turnover_delta": float(
                active["turnover"].sum()
                - passive["turnover"].sum()
            ),
        })

    result = pd.DataFrame(rows)

    np.testing.assert_allclose(
        result["net_log_return_delta"].sum(),
        strategy["net_log_return"].sum()
        - benchmark["net_log_return"].sum(),
        rtol=0,
        atol=1e-10,
    )

    return result
