"""Historical economic analysis by market regime.

ATR Quant ML
BUILD 012 - EXP005
AlgoTradingResearch.com
"""

from pathlib import Path
import hashlib
import time

import numpy as np
import pandas as pd
import yaml

from analyze_regime_predictions import (
    CONFIG,
    DIMENSIONS,
    load_dataset,
)

from atr_quant_ml.regimes.economic_data import (
    STRATEGIES,
    load_frozen_economic_data,
    align_economic_data,
)

from atr_quant_ml.regimes.economic import (
    evaluate_economic_models,
)

from atr_quant_ml.regimes.attribution import (
    ADDITIVE_COLUMNS,
    attribute_economic_regimes,
    paired_log_attribution,
)


BENCHMARKS = tuple(
    name for name in STRATEGIES
    if name != "exp004"
)

DISPLAY_COLUMNS = [
    "strategy",
    "observations",
    "mean_daily_return",
    "conditional_annualized_mean",
    "conditional_annualized_volatility",
    "conditional_sharpe",
    "profit_factor",
    "market_exposure",
    "turnover",
    "total_cost_rate",
    "gross_log_return",
    "log_cost_drag",
    "net_log_return",
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_snapshot(config):

    paths = {
        Path(config["data"]["reference"]):
        config["data"]["expected_sha256"]
    }

    predictive = config["predictive"]

    for fold in predictive["prediction_folds"]:

        name = f"fold_{fold}"

        path = (
            Path(predictive["directory"])
            / f"{name}_predictions.csv"
        )

        paths[path] = predictive["expected_sha256"][name]

    economic = config["economic"]

    for filename, digest in economic["expected_sha256"].items():

        path = Path(economic["directory"]) / filename

        paths[path] = digest

    for path, digest in paths.items():

        if sha256(path) != digest:
            raise ValueError(f"Source hash mismatch: {path}")

    return paths


def print_table(title, frame, columns=None):

    print(f"\n===== {title} =====")

    if columns is not None:
        frame = frame[columns]

    print(
        frame.round(8).to_string(index=False)
    )


def evaluate_scope(
    market,
    strategies,
    settings,
    minimum,
    scope,
    fold=None,
):

    global_table = evaluate_economic_models(
        strategies,
        periods_per_year=settings["periods_per_year"],
        risk_free_rate=settings["risk_free_rate"],
        ddof=settings["ddof"],
    )

    global_table.insert(0, "scope", scope)
    global_table.insert(1, "fold", fold)

    global_table["dimension"] = "global"
    global_table["regime"] = "all"

    regime_tables = []
    paired_tables = []

    for dimension, states in DIMENSIONS.items():

        regimes = market[dimension]

        table = attribute_economic_regimes(
            strategies,
            regimes,
            states,
            minimum_observations=minimum,
            periods_per_year=settings["periods_per_year"],
            risk_free_rate=settings["risk_free_rate"],
        )

        table.insert(0, "scope", scope)
        table.insert(1, "fold", fold)

        regime_tables.append(table)

        for benchmark in BENCHMARKS:

            comparison = paired_log_attribution(
                strategies["exp004"],
                strategies[benchmark],
                regimes,
                states,
            )

            comparison.insert(0, "scope", scope)
            comparison.insert(1, "fold", fold)
            comparison.insert(2, "strategy", "exp004")
            comparison.insert(3, "benchmark", benchmark)

            comparison["minimum_sample_met"] = (
                comparison["observations"] >= minimum
            )

            paired_tables.append(comparison)

    return (
        global_table,
        pd.concat(regime_tables, ignore_index=True),
        pd.concat(paired_tables, ignore_index=True),
    )


def validate_partition(global_table, regime_table):

    for dimension in DIMENSIONS:

        selected = regime_table.loc[
            regime_table["dimension"].eq(dimension)
        ]

        for strategy in STRATEGIES:

            total = global_table.loc[
                global_table["strategy"].eq(strategy)
            ].iloc[0]

            subset = selected.loc[
                selected["strategy"].eq(strategy)
            ]

            for column in ADDITIVE_COLUMNS:

                np.testing.assert_allclose(
                    subset[column].sum(),
                    total[column],
                    rtol=0,
                    atol=1e-10,
                    err_msg=f"{dimension}: {strategy}: {column}",
                )

            np.testing.assert_allclose(
                subset["observation_weight"].sum(),
                1.0,
                rtol=0,
                atol=1e-12,
            )

            np.testing.assert_allclose(
                subset["exposure_contribution"].sum(),
                total["market_exposure"],
                rtol=0,
                atol=1e-12,
            )

            np.testing.assert_allclose(
                subset["total_variance_contribution"].sum(),
                total["daily_volatility"] ** 2,
                rtol=0,
                atol=1e-12,
            )


def validate_fold_aggregation(
    global_table,
    fold_table,
    regime_table,
    fold_regimes,
):

    for strategy in STRATEGIES:

        total = global_table.loc[
            global_table["strategy"].eq(strategy)
        ].iloc[0]

        subset = fold_table.loc[
            fold_table["strategy"].eq(strategy)
        ]

        for column in ADDITIVE_COLUMNS:

            np.testing.assert_allclose(
                subset[column].sum(),
                total[column],
                rtol=0,
                atol=1e-10,
            )

        weighted_mean = (
            subset["mean_daily_return"]
            * subset["observations"]
        ).sum() / total["observations"]

        np.testing.assert_allclose(
            weighted_mean,
            total["mean_daily_return"],
            rtol=0,
            atol=1e-12,
        )

        weights = (
            subset["observations"]
            / total["observations"]
        )

        variance = (
            weights
            * (
                subset["daily_volatility"] ** 2
                + (
                    subset["mean_daily_return"]
                    - total["mean_daily_return"]
                ) ** 2
            )
        ).sum()

        np.testing.assert_allclose(
            variance,
            total["daily_volatility"] ** 2,
            rtol=0,
            atol=1e-12,
        )

    keys = ["dimension", "regime", "strategy"]

    pooled = regime_table.set_index(keys).sort_index()

    aggregated = (
        fold_regimes
        .groupby(keys, observed=True)[list(ADDITIVE_COLUMNS)]
        .sum()
        .sort_index()
    )

    assert pooled.index.equals(aggregated.index)

    for column in ADDITIVE_COLUMNS:

        np.testing.assert_allclose(
            pooled[column],
            aggregated[column],
            rtol=0,
            atol=1e-10,
        )


def validate_paired_aggregation(pooled, folds):

    keys = ["dimension", "regime", "benchmark"]

    columns = [
        "observations",
        "gross_log_return_delta",
        "log_cost_saving",
        "net_log_return_delta",
        "turnover_delta",
    ]

    expected = pooled.set_index(keys).sort_index()

    actual = (
        folds.groupby(keys, observed=True)[columns]
        .sum()
        .sort_index()
    )

    assert expected.index.equals(actual.index)

    for column in columns:

        np.testing.assert_allclose(
            expected[column],
            actual[column],
            rtol=0,
            atol=1e-10,
        )


def validate_metrics(table):

    assert (
        table["positive_days"]
        + table["negative_days"]
        + table["flat_days"]
    ).eq(table["observations"]).all()

    assert (
        table["invested_days"] <= table["observations"]
    ).all()

    observed = table["observations"].gt(0)
    absent = ~observed

    assert table.loc[
        observed, "market_exposure"
    ].between(0, 1).all()

    assert table.loc[
        observed, "daily_volatility"
    ].ge(0).all()

    assert table.loc[
        absent, "conditional_sharpe"
    ].isna().all()

    assert table.loc[
        absent, "mean_daily_return"
    ].isna().all()

    for column in ADDITIVE_COLUMNS:
        assert table.loc[absent, column].eq(0).all()

    zero_volatility = (
        observed & table["daily_volatility"].eq(0)
    )

    assert table.loc[
        zero_volatility, "conditional_sharpe"
    ].isna().all()

    np.testing.assert_allclose(
        table["net_log_return"],
        table["gross_log_return"]
        - table["log_cost_drag"],
        rtol=0,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        table["turnover"],
        table["regular_turnover"]
        + table["terminal_turnover"],
        rtol=0,
        atol=1e-10,
    )


def comparison_table(metrics):

    keys = ["dimension", "regime"]

    columns = [
        "observations",
        "conditional_sharpe",
        "mean_daily_return",
        "conditional_annualized_volatility",
        "market_exposure",
        "net_log_return",
    ]

    active = metrics.loc[
        metrics["strategy"].eq("exp004"),
        keys + columns,
    ]

    tables = []

    for benchmark in BENCHMARKS:

        reference = metrics.loc[
            metrics["strategy"].eq(benchmark),
            keys + columns,
        ]

        merged = active.merge(
            reference,
            on=keys,
            suffixes=("_active", "_benchmark"),
            validate="one_to_one",
        )

        assert merged["observations_active"].eq(
            merged["observations_benchmark"]
        ).all()

        result = merged[keys].copy()

        result["benchmark"] = benchmark
        result["observations"] = merged["observations_active"]

        for column in columns[1:]:

            result[f"{column}_delta"] = (
                merged[f"{column}_active"]
                - merged[f"{column}_benchmark"]
            )

        tables.append(result)

    return pd.concat(tables, ignore_index=True)


def main():

    started = time.perf_counter()

    config = yaml.safe_load(
        CONFIG.read_text(encoding="utf-8")
    )

    settings = config["economic"]

    minimum = config["research"][
        "minimum_regime_observations"
    ]

    assert settings["ddof"] == 0

    snapshot = source_snapshot(config)

    assert len(snapshot) == 20

    market = load_dataset(config)

    strategies = load_frozen_economic_data(settings)

    aligned = align_economic_data(
        market,
        strategies,
        tolerance=settings["numeric_tolerance"],
    )

    assert len(market) == 6824
    assert len(aligned) == 9

    print("ATR QUANT ML | BUILD 012 I.6 | EXP005")
    print("HISTORICAL ECONOMIC ANALYSIS")
    print("Observations:", len(market))
    print("Strategies:", len(aligned))
    print("Start:", market.index.min())
    print("End:", market.index.max())
    print("Minimum regime observations:", minimum)
    print("Pinned source files:", len(snapshot))

    global_table, regimes, paired = evaluate_scope(
        market,
        aligned,
        settings,
        minimum,
        scope="pooled",
    )

    validate_partition(global_table, regimes)

    fold_tables = []
    fold_regime_tables = []
    fold_paired_tables = []

    for fold in config["research"]["validation_folds"]:

        mask = market["fold"].eq(fold)

        fold_market = market.loc[mask]

        fold_strategies = {
            name: frame.loc[mask]
            for name, frame in aligned.items()
        }

        assert len(fold_market) == 1706

        fold_global, fold_regime, fold_paired = evaluate_scope(
            fold_market,
            fold_strategies,
            settings,
            minimum,
            scope="fold",
            fold=fold,
        )

        validate_partition(fold_global, fold_regime)

        fold_tables.append(fold_global)
        fold_regime_tables.append(fold_regime)
        fold_paired_tables.append(fold_paired)

    folds = pd.concat(fold_tables, ignore_index=True)

    fold_regimes = pd.concat(
        fold_regime_tables,
        ignore_index=True,
    )

    fold_paired = pd.concat(
        fold_paired_tables,
        ignore_index=True,
    )

    metrics = pd.concat(
        [global_table, regimes, folds, fold_regimes],
        ignore_index=True,
    )

    comparisons = pd.concat(
        [paired, fold_paired],
        ignore_index=True,
    )

    assert len(global_table) == 9
    assert len(regimes) == 324
    assert len(folds) == 36
    assert len(fold_regimes) == 1296
    assert len(metrics) == 1665

    assert len(paired) == 288
    assert len(fold_paired) == 1152
    assert len(comparisons) == 1440

    assert not metrics.duplicated(
        ["scope", "fold", "dimension", "regime", "strategy"]
    ).any()

    assert not comparisons.duplicated(
        ["scope", "fold", "dimension", "regime", "benchmark"]
    ).any()

    validate_metrics(metrics)

    validate_fold_aggregation(
        global_table,
        folds,
        regimes,
        fold_regimes,
    )

    validate_paired_aggregation(paired, fold_paired)

    np.testing.assert_allclose(
        comparisons["net_log_return_delta"],
        comparisons["gross_log_return_delta"]
        + comparisons["log_cost_saving"],
        rtol=0,
        atol=1e-10,
    )

    print_table(
        "GLOBAL ECONOMIC PERFORMANCE",
        global_table,
        DISPLAY_COLUMNS,
    )

    for dimension in DIMENSIONS:

        subset = regimes.loc[
            regimes["dimension"].eq(dimension)
        ]

        print_table(
            f"{dimension.upper()} - ALL STRATEGIES",
            subset,
            ["regime", "episodes"] + DISPLAY_COLUMNS,
        )

        print_table(
            f"{dimension.upper()} - RISK ATTRIBUTION",
            subset,
            [
                "regime",
                "strategy",
                "observations",
                "observation_weight",
                "arithmetic_return_contribution",
                "exposure_contribution",
                "within_regime_variance",
                "between_regime_variance",
                "total_variance_contribution",
                "variance_share",
            ],
        )

        print_table(
            f"{dimension.upper()} - PAIRED ATTRIBUTION",
            paired.loc[paired["dimension"].eq(dimension)],
        )

    print_table(
        "WALK-FORWARD ECONOMIC PERFORMANCE",
        folds,
        ["fold"] + DISPLAY_COLUMNS,
    )

    print_table(
        "WALK-FORWARD REGIME PERFORMANCE",
        fold_regimes,
        ["fold", "dimension", "regime", "episodes"]
        + DISPLAY_COLUMNS,
    )

    print_table(
        "WALK-FORWARD PAIRED ATTRIBUTION",
        fold_paired,
    )

    print_table(
        "WALK-FORWARD RISK ATTRIBUTION",
        fold_regimes,
        [
            "fold",
            "dimension",
            "regime",
            "strategy",
            "observations",
            "observation_weight",
            "within_regime_variance",
            "between_regime_variance",
            "variance_share",
        ],
    )

    eligible = regimes.loc[
        regimes["dimension"].eq("composite_regime")
        & regimes["minimum_sample_met"]
    ]

    active = eligible.loc[
        eligible["strategy"].eq("exp004")
    ]

    assert len(active) == 13
    assert active["observations"].sum() == 6325

    relative = comparison_table(eligible)

    assert len(relative) == 104

    print_table(
        "ELIGIBLE COMPOSITE REGIME COMPARISONS",
        relative,
    )

    stability = []

    for benchmark in BENCHMARKS:

        subset = relative.loc[
            relative["benchmark"].eq(benchmark)
        ]

        sharpe = subset["conditional_sharpe_delta"]
        returns = subset["mean_daily_return_delta"]

        stability.append({
            "benchmark": benchmark,
            "eligible_regimes": len(subset),
            "defined_sharpe_comparisons": sharpe.notna().sum(),
            "positive_sharpe_delta": sharpe.gt(0).sum(),
            "positive_mean_return_delta": returns.gt(0).sum(),
            "positive_net_log_delta": (
                subset["net_log_return_delta"].gt(0).sum()
            ),
        })

    print_table(
        "COMPOSITE REGIME COMPARISON SUMMARY",
        pd.DataFrame(stability),
    )

    focus_name = "bear|medium|stress"

    focus = regimes.loc[
        regimes["dimension"].eq("composite_regime")
        & regimes["regime"].eq(focus_name)
    ]

    assert len(focus) == 9
    assert focus["observations"].eq(224).all()
    assert focus["episodes"].eq(40).all()

    print_table(
        "FOCUS REGIME - ECONOMIC PERFORMANCE",
        focus,
        ["regime", "episodes"] + DISPLAY_COLUMNS,
    )

    print_table(
        "FOCUS REGIME - PAIRED ATTRIBUTION",
        paired.loc[
            paired["dimension"].eq("composite_regime")
            & paired["regime"].eq(focus_name)
        ],
    )

    print_table(
        "FOCUS REGIME - WALK-FORWARD PERFORMANCE",
        fold_regimes.loc[
            fold_regimes["dimension"].eq("composite_regime")
            & fold_regimes["regime"].eq(focus_name)
        ],
        ["fold", "episodes", "minimum_sample_met"]
        + DISPLAY_COLUMNS,
    )

    print_table(
        "FOCUS REGIME - WALK-FORWARD COMPARISONS",
        fold_paired.loc[
            fold_paired["dimension"].eq("composite_regime")
            & fold_paired["regime"].eq(focus_name)
        ],
    )

    print("\n===== FINAL SOURCE INTEGRITY =====")

    for path, digest in snapshot.items():

        assert sha256(path) == digest, path

        print(f"{path}: SHA256 PASS")

    print("\n===== FINAL VALIDATION =====")

    print("Global metric rows:", len(global_table))
    print("Regime metric rows:", len(regimes))
    print("Fold metric rows:", len(folds))
    print("Fold-regime metric rows:", len(fold_regimes))
    print("Total economic metric rows:", len(metrics))
    print("Total paired attribution rows:", len(comparisons))
    print("Eligible composite regimes:", len(active))
    print("Eligible composite observations:", active["observations"].sum())
    print("Metric coverage: PASS")
    print("Unique evaluation keys: PASS")
    print("Return attribution: PASS")
    print("Cost attribution: PASS")
    print("Exposure attribution: PASS")
    print("Variance attribution: PASS")
    print("Fold aggregation: PASS")
    print("Paired fold aggregation: PASS")
    print("Empty regime handling: PASS")
    print("Source integrity: PASS")
    print("Strategy recalculation: NO")
    print("Model retraining: NO")
    print("Final holdout accessed: NO")
    print("Portfolio optimization: NO")
    print("Statistical significance claimed: NO")
    print("Research scope: EXPLORATORY")

    print(
        "Execution seconds:",
        round(time.perf_counter() - started, 3),
    )

    print("STATUS: BUILD 012 I.6 HISTORICAL ANALYSIS PASSED")


if __name__ == "__main__":
    main()
