"""Historical predictive performance by market regime.

ATR Quant ML
BUILD 012 - EXP005
AlgoTradingResearch.com
"""

from pathlib import Path
from itertools import product
import hashlib

import numpy as np
import pandas as pd
import yaml

from atr_quant_ml.regimes.classification import (
    build_causal_market_frame,
)
from atr_quant_ml.regimes.trend import (
    classify_trend_regime,
)
from atr_quant_ml.regimes.volatility import (
    classify_volatility_regime,
)
from atr_quant_ml.regimes.drawdown import (
    classify_drawdown_regime,
)
from atr_quant_ml.regimes.predictive_data import (
    MODELS,
    load_frozen_predictions,
    align_frozen_predictions,
)
from atr_quant_ml.regimes.predictive import (
    evaluate_models,
    evaluate_by_regime,
    evaluate_by_fold,
)


CONFIG = Path("configs/market_regimes_exp005.yaml")

DIMENSIONS = {
    "trend_regime": ["bull", "sideways", "bear"],
    "volatility_regime": ["low", "medium", "high"],
    "drawdown_regime": [
        "normal", "correction", "stress"
    ],
}

DIMENSIONS["composite_regime"] = [
    "|".join(states)
    for states in product(
        DIMENSIONS["trend_regime"],
        DIMENSIONS["volatility_regime"],
        DIMENSIONS["drawdown_regime"],
    )
]

DISPLAY_COLUMNS = [
    "model",
    "observations",
    "positive_rate",
    "predicted_positive_rate",
    "accuracy",
    "balanced_accuracy",
    "roc_auc",
    "mcc",
    "precision",
    "recall",
    "specificity",
    "f1",
    "accuracy_edge_vs_always_up",
]


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def display(frame, columns=None):
    if columns is not None:
        frame = frame[columns]

    print(
        frame.round(6).to_string(index=False)
    )


def load_dataset(config):
    settings = config["data"]
    predictive = config["predictive"]

    path = Path(settings["reference"])

    assert sha256(path) == settings[
        "expected_sha256"
    ]

    market = pd.read_csv(
        path,
        parse_dates=["Date", "source_date"],
    ).set_index("Date")

    assert len(market) == settings[
        "expected_observations"
    ]

    assert market.index.is_unique
    assert market.index.is_monotonic_increasing

    assert market.index.min() == pd.Timestamp(
        settings["expected_start"]
    )

    assert market.index.max() == pd.Timestamp(
        settings["expected_end"]
    )

    assert (
        market["source_date"] < market.index
    ).all()

    assert np.array_equal(
        market["source_date"].iloc[1:].to_numpy(),
        market.index[:-1].to_numpy(),
    )

    causal = build_causal_market_frame(
        market["asset_return"],
        information_lag=settings["information_lag"],
        initial_index_value=settings[
            "initial_index_value"
        ],
    )

    trend = classify_trend_regime(
        causal["market_index"],
        **config["trend"],
    )

    volatility = classify_volatility_regime(
        causal["known_return"],
        **config["volatility"],
    )

    drawdown = classify_drawdown_regime(
        causal["market_drawdown"],
        **config["drawdown"],
    )

    market = market.join(
        [causal, trend, volatility, drawdown]
    )

    market = market.loc[
        market["fold"].isin(
            config["research"]["validation_folds"]
        )
    ].copy()

    predictions = load_frozen_predictions(
        predictive
    )

    aligned = align_frozen_predictions(
        market,
        predictions,
        probability_tolerance=predictive[
            "probability_tolerance"
        ],
    )

    assert len(aligned) == predictive[
        "expected_validation_observations"
    ]

    assert aligned["source_date"].min() == (
        pd.Timestamp(
            predictive["expected_source_start"]
        )
    )

    assert aligned["source_date"].max() == (
        pd.Timestamp(
            predictive["expected_source_end"]
        )
    )

    assert aligned["prediction_fold"].value_counts(
    ).sort_index().tolist() == [1706] * 4

    assert aligned["prediction_fold"].is_monotonic_increasing

    assert aligned["target"].sum() == 4414

    aligned["composite_regime"] = (
        aligned["trend_regime"].astype(str)
        + "|"
        + aligned["volatility_regime"].astype(str)
        + "|"
        + aligned["drawdown_regime"].astype(str)
    )

    for dimension, states in DIMENSIONS.items():
        assert aligned[dimension].isin(states).all()

    return aligned


def evaluate_regimes(
    frame,
    threshold,
    minimum,
):
    tables = []

    for dimension, states in DIMENSIONS.items():
        result = evaluate_by_regime(
            frame,
            dimension,
            states,
            models=MODELS,
            threshold=threshold,
            minimum_observations=minimum,
        )

        for model in MODELS:
            subset = result.loc[
                result["model"].eq(model)
            ]

            assert subset["observations"].sum() == (
                len(frame)
            )

        tables.append(result)

    return pd.concat(
        tables,
        ignore_index=True,
    )


def within_fold_auc(frame):
    """Aggregate only within-fold positive/negative pairs."""

    rows = []

    for model, subset in frame.groupby(
        "model",
        sort=False,
    ):
        valid = subset.loc[
            subset["roc_auc"].notna()
        ].copy()

        weights = (
            valid["positives"].astype(float)
            * valid["negatives"].astype(float)
        )

        total_weight = weights.sum()

        weighted_auc = (
            np.average(
                valid["roc_auc"],
                weights=weights,
            )
            if total_weight > 0
            else np.nan
        )

        rows.append({
            "model": model,
            "valid_folds": len(valid),
            "within_fold_pairs": int(total_weight),
            "mean_fold_auc": valid["roc_auc"].mean(),
            "pair_weighted_fold_auc": weighted_auc,
            "minimum_fold_auc": valid["roc_auc"].min(),
            "maximum_fold_auc": valid["roc_auc"].max(),
            "folds_auc_above_050": int(
                valid["roc_auc"].gt(0.50).sum()
            ),
        })

    return pd.DataFrame(rows)


def model_comparison(regimes):
    keys = ["dimension", "regime"]

    columns = [
        *keys,
        "observations",
        "episodes",
        "positive_rate",
        "eligible_for_comparison",
        "accuracy",
        "balanced_accuracy",
        "roc_auc",
        "mcc",
    ]

    lstm = regimes.loc[
        regimes["model"].eq("lstm"),
        columns,
    ].copy()

    logistic = regimes.loc[
        regimes["model"].eq("logistic"),
        [
            *keys,
            "accuracy",
            "balanced_accuracy",
            "roc_auc",
            "mcc",
        ],
    ].copy()

    result = lstm.merge(
        logistic,
        on=keys,
        suffixes=("_lstm", "_logistic"),
        validate="one_to_one",
    )

    for metric in [
        "accuracy",
        "balanced_accuracy",
        "roc_auc",
        "mcc",
    ]:
        result[f"{metric}_difference"] = (
            result[f"{metric}_lstm"]
            - result[f"{metric}_logistic"]
        )

    result["lstm_accuracy_edge_vs_always_up"] = (
        result["accuracy_lstm"]
        - result["positive_rate"]
    )

    return result


def validate_metrics(frame):
    counts = (
        frame["true_positive"]
        + frame["true_negative"]
        + frame["false_positive"]
        + frame["false_negative"]
    )

    assert counts.eq(
        frame["observations"]
    ).all()

    assert (
        frame["positives"] + frame["negatives"]
    ).eq(frame["observations"]).all()

    assert (
        frame["true_positive"]
        + frame["false_negative"]
    ).eq(frame["positives"]).all()

    assert (
        frame["true_negative"]
        + frame["false_positive"]
    ).eq(frame["negatives"]).all()

    for column in [
        "accuracy",
        "balanced_accuracy",
        "roc_auc",
        "precision",
        "recall",
        "specificity",
        "f1",
    ]:
        valid = frame[column].dropna()

        assert valid.between(0, 1).all()

    assert frame["mcc"].dropna().between(
        -1, 1
    ).all()

    undefined = frame.loc[
        ~frame["both_classes_present"].astype(bool)
    ]

    assert undefined[
        ["roc_auc", "balanced_accuracy", "mcc"]
    ].isna().all().all()


def main():
    print("ATR QUANT ML | BUILD 012 G.5 | EXP005")
    print("HISTORICAL CONDITIONAL PREDICTIVE ANALYSIS")

    config = yaml.safe_load(
        CONFIG.read_text(encoding="utf-8")
    )

    predictive = config["predictive"]

    threshold = predictive[
        "classification_threshold"
    ]

    minimum = config["research"][
        "minimum_regime_observations"
    ]

    assert threshold == 0.50
    assert minimum == 100

    assert predictive["target_horizon"] == 21

    frame = load_dataset(config)

    print("\n===== RESEARCH DATASET =====")
    print("Observations:", len(frame))
    print("Execution start:", frame.index.min())
    print("Execution end:", frame.index.max())
    print("Source start:", frame["source_date"].min())
    print("Source end:", frame["source_date"].max())
    print("Target horizon:", predictive["target_horizon"])
    print("Classification threshold:", threshold)
    print("Minimum regime observations:", minimum)
    print("Positive targets:", int(frame["target"].sum()))
    print("Positive rate:", frame["target"].mean())

    global_metrics = evaluate_models(
        frame,
        models=MODELS,
        threshold=threshold,
    )

    print("\n===== GLOBAL PREDICTIVE PERFORMANCE =====")

    display(
        global_metrics,
        DISPLAY_COLUMNS,
    )

    regimes = evaluate_regimes(
        frame,
        threshold,
        minimum,
    )

    for dimension in DIMENSIONS:
        print(f"\n===== {dimension.upper()} =====")

        subset = regimes.loc[
            regimes["dimension"].eq(dimension)
        ]

        display(
            subset,
            [
                "regime",
                "episodes",
                "eligible_for_comparison",
                *DISPLAY_COLUMNS,
            ],
        )

    folds = evaluate_by_fold(
        frame,
        models=MODELS,
        threshold=threshold,
    )

    print("\n===== WALK-FORWARD PREDICTIVE PERFORMANCE =====")

    display(
        folds,
        ["fold", *DISPLAY_COLUMNS],
    )

    print("\n===== WITHIN-FOLD AUC AGGREGATION =====")

    display(
        within_fold_auc(folds)
    )

    fold_regime_tables = []

    for fold, subset in frame.groupby(
        "prediction_fold",
        sort=True,
    ):
        result = evaluate_regimes(
            subset,
            threshold,
            minimum,
        )

        result.insert(0, "fold", fold)

        fold_regime_tables.append(result)

    fold_regimes = pd.concat(
        fold_regime_tables,
        ignore_index=True,
    )

    print("\n===== REGIME X FOLD PERFORMANCE =====")

    display(
        fold_regimes,
        [
            "fold",
            "dimension",
            "regime",
            "episodes",
            "eligible_for_comparison",
            *DISPLAY_COLUMNS,
        ],
    )

    print("\n===== WITHIN-FOLD AUC BY REGIME =====")

    within_tables = []

    for (dimension, regime), subset in (
        fold_regimes.groupby(
            ["dimension", "regime"],
            sort=False,
        )
    ):
        result = within_fold_auc(subset)

        result.insert(0, "regime", regime)
        result.insert(0, "dimension", dimension)

        within_tables.append(result)

    within_regimes = pd.concat(
        within_tables,
        ignore_index=True,
    )

    display(within_regimes)

    comparisons = model_comparison(regimes)

    print("\n===== LSTM VS LOGISTIC BY REGIME =====")

    display(comparisons)

    eligible = comparisons.loc[
        comparisons["eligible_for_comparison"]
        & comparisons["dimension"].eq(
            "composite_regime"
        )
    ].copy()

    print("\n===== ELIGIBLE COMPOSITE REGIMES =====")

    display(
        eligible.sort_values(
            "roc_auc_lstm",
            ascending=False,
        ),
        [
            "regime",
            "observations",
            "episodes",
            "positive_rate",
            "accuracy_lstm",
            "balanced_accuracy_lstm",
            "roc_auc_lstm",
            "roc_auc_logistic",
            "roc_auc_difference",
            "mcc_lstm",
            "lstm_accuracy_edge_vs_always_up",
        ],
    )

    print("\n===== LSTM COMPOSITE RESEARCH SUMMARY =====")

    print("Eligible regimes:", len(eligible))

    print(
        "AUC above 0.50:",
        int(eligible["roc_auc_lstm"].gt(0.50).sum()),
    )

    print(
        "AUC above logistic:",
        int(eligible["roc_auc_difference"].gt(0).sum()),
    )

    print(
        "Balanced accuracy above 0.50:",
        int(
            eligible["balanced_accuracy_lstm"]
            .gt(0.50).sum()
        ),
    )

    print(
        "Positive MCC:",
        int(eligible["mcc_lstm"].gt(0).sum()),
    )

    print(
        "Accuracy above always-up:",
        int(
            eligible["lstm_accuracy_edge_vs_always_up"]
            .gt(0).sum()
        ),
    )

    print("\n===== LSTM COMPOSITE FOLD STABILITY =====")

    lstm_folds = fold_regimes.loc[
        fold_regimes["model"].eq("lstm")
        & fold_regimes["dimension"].eq(
            "composite_regime"
        )
        & fold_regimes["regime"].isin(
            eligible["regime"]
        )
    ]

    stability = []

    for regime, subset in lstm_folds.groupby(
        "regime",
        sort=False,
    ):
        valid = subset.loc[
            subset["roc_auc"].notna()
        ]

        sufficient = valid.loc[
            valid["minimum_sample_met"]
        ]

        stability.append({
            "regime": regime,
            "observed_folds": int(
                subset["observed"].sum()
            ),
            "valid_auc_folds": len(valid),
            "eligible_folds": len(sufficient),
            "auc_above_050_folds": int(
                valid["roc_auc"].gt(0.50).sum()
            ),
            "eligible_auc_above_050_folds": int(
                sufficient["roc_auc"].gt(0.50).sum()
            ),
            "mean_fold_auc": valid["roc_auc"].mean(),
            "minimum_fold_auc": valid["roc_auc"].min(),
            "maximum_fold_auc": valid["roc_auc"].max(),
        })

    display(pd.DataFrame(stability))

    print("\n===== QUALITY VERIFICATION =====")

    tables = {
        "global": global_metrics,
        "regimes": regimes,
        "folds": folds,
        "fold_regimes": fold_regimes,
    }

    expected = {
        "global": 4,
        "regimes": 144,
        "folds": 16,
        "fold_regimes": 576,
    }

    for name, table in tables.items():
        validate_metrics(table)

        assert len(table) == expected[name]

        print(f"{name}: {len(table)} rows - PASS")

    total = sum(
        len(table)
        for table in tables.values()
    )

    assert total == 740

    assert len(comparisons) == 36
    assert len(within_regimes) == 144

    composite = regimes.loc[
        regimes["dimension"].eq("composite_regime")
        & regimes["model"].eq("lstm")
    ]

    assert len(composite) == 27
    assert composite["observed"].sum() == 26
    assert composite["minimum_sample_met"].sum() == 13

    assert composite.loc[
        composite["minimum_sample_met"],
        "observations",
    ].sum() == 6325

    assert len(eligible) == 13

    majority = global_metrics.loc[
        global_metrics["model"].eq("majority")
    ].iloc[0]

    assert np.isclose(
        majority["accuracy"],
        frame["target"].mean(),
    )

    assert np.isclose(
        majority["roc_auc"],
        0.50,
    )

    assert np.isclose(
        majority["balanced_accuracy"],
        0.50,
    )

    print("Total primary metric rows:", total)
    print("Confusion matrix consistency: PASS")
    print("Metric range verification: PASS")
    print("Undefined metric verification: PASS")
    print("Regime coverage verification: PASS")
    print("Majority baseline verification: PASS")

    print("\n===== FINAL SOURCE INTEGRITY =====")

    settings = config["data"]

    assert sha256(
        Path(settings["reference"])
    ) == settings["expected_sha256"]

    for fold in predictive["prediction_folds"]:
        name = f"fold_{fold}"

        path = (
            Path(predictive["directory"])
            / f"{name}_predictions.csv"
        )

        assert sha256(path) == predictive[
            "expected_sha256"
        ][name]

        print(f"{name}: SHA256 PASS")

    print("Source integrity: PASS")
    print("Model retraining: NO")
    print("Threshold optimization: NO")
    print("Final holdout accessed: NO")
    print("Portfolio optimization: NO")
    print("Label maturity verification: SOURCE CODE ONLY")
    print("Statistical inference: NOT PERFORMED")
    print("Research scope: EXPLORATORY")

    print(
        "\nSTATUS: BUILD 012 G.5 "
        "HISTORICAL PREDICTIVE ANALYSIS PASSED"
    )


if __name__ == "__main__":
    main()
