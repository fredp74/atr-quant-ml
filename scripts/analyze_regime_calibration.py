"""Historical probability calibration by market regime.

ATR Quant ML
BUILD 012 - EXP005
AlgoTradingResearch.com
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from analyze_regime_predictions import (
    CONFIG,
    DIMENSIONS,
    load_dataset,
    sha256,
)

from atr_quant_ml.regimes.calibration import (
    CALIBRATION_MODELS,
    reliability_table,
    evaluate_calibration_models,
)


DISPLAY_COLUMNS = [
    "model",
    "observations",
    "positive_rate",
    "mean_probability",
    "probability_std",
    "calibration_bias",
    "brier_score",
    "reference_brier_score",
    "brier_skill_score",
    "log_loss",
    "ece",
    "mce",
    "occupied_bins",
]


def display(frame, columns=None):
    if columns is not None:
        frame = frame[columns]

    print(
        frame.round(6).to_string(index=False)
    )


def evaluate_group(
    frame,
    scope,
    fold,
    dimension,
    regime,
    settings,
    minimum,
):
    """Evaluate one fixed historical research group."""

    models = tuple(settings["models"])

    metrics = evaluate_calibration_models(
        frame,
        models=models,
        reference_model=settings["reference_model"],
        n_bins=settings["n_bins"],
        epsilon=settings["log_loss_epsilon"],
    )

    metadata = {
        "scope": scope,
        "fold": fold,
        "dimension": dimension,
        "regime": regime,
    }

    for key, value in reversed(
        list(metadata.items())
    ):
        metrics.insert(0, key, value)

    metrics["observed"] = len(frame) > 0

    metrics["minimum_sample_met"] = (
        len(frame) >= minimum
    )

    metrics["eligible_for_comparison"] = (
        metrics["minimum_sample_met"]
        & metrics["both_classes_present"]
    )

    reliability = []

    for model in models:
        table = reliability_table(
            frame["target"],
            frame[model],
            n_bins=settings["n_bins"],
        )

        table.insert(0, "model", model)

        for key, value in reversed(
            list(metadata.items())
        ):
            table.insert(0, key, value)

        reliability.append(table)

    return metrics, pd.concat(
        reliability,
        ignore_index=True,
    )


def evaluate_research(
    frame,
    settings,
    minimum,
):
    """Evaluate all predefined scopes."""

    metric_tables = []
    reliability_tables = []

    def collect(
        subset,
        scope,
        fold,
        dimension,
        regime,
    ):
        metrics, reliability = evaluate_group(
            subset,
            scope,
            fold,
            dimension,
            regime,
            settings,
            minimum,
        )

        metric_tables.append(metrics)
        reliability_tables.append(reliability)

    collect(
        frame,
        "global",
        0,
        "all",
        "all",
    )

    for dimension, states in DIMENSIONS.items():
        for state in states:
            collect(
                frame.loc[
                    frame[dimension].eq(state)
                ],
                "regime",
                0,
                dimension,
                state,
            )

    for fold, subset in frame.groupby(
        "prediction_fold",
        sort=True,
    ):
        collect(
            subset,
            "fold",
            int(fold),
            "all",
            "all",
        )

        for dimension, states in DIMENSIONS.items():
            for state in states:
                collect(
                    subset.loc[
                        subset[dimension].eq(state)
                    ],
                    "fold_regime",
                    int(fold),
                    dimension,
                    state,
                )

    return (
        pd.concat(
            metric_tables,
            ignore_index=True,
        ),
        pd.concat(
            reliability_tables,
            ignore_index=True,
        ),
    )


def validate_results(
    metrics,
    reliability,
    frame,
    settings,
):
    """Verify coverage and numerical consistency."""

    assert len(metrics) == 555
    assert len(reliability) == 5550

    expected = {
        "global": 3,
        "regime": 108,
        "fold": 12,
        "fold_regime": 432,
    }

    assert (
        metrics["scope"]
        .value_counts()
        .to_dict()
        == expected
    )

    keys = [
        "scope",
        "fold",
        "dimension",
        "regime",
        "model",
    ]

    assert not metrics.duplicated(keys).any()

    assert not reliability.duplicated(
        keys + ["bin"]
    ).any()

    assert (
        metrics["positives"]
        + metrics["negatives"]
    ).eq(metrics["observations"]).all()

    for column in [
        "brier_score",
        "reference_brier_score",
        "ece",
        "mce",
        "positive_rate",
        "mean_probability",
        "minimum_probability",
        "maximum_probability",
    ]:
        assert metrics[column].dropna().between(
            0.0, 1.0
        ).all()

    assert metrics["log_loss"].dropna().ge(
        0.0
    ).all()

    assert metrics["brier_skill_score"].dropna().le(
        1.0 + 1e-12
    ).all()

    observed = metrics.loc[
        metrics["observed"]
    ]

    assert (
        observed["calibration_bias"].abs()
        <= observed["ece"] + 1e-12
    ).all()

    assert (
        observed["ece"]
        <= observed["mce"] + 1e-12
    ).all()

    assert np.allclose(
        observed["calibration_bias"],
        observed["mean_probability"]
        - observed["positive_rate"],
        rtol=0,
        atol=1e-12,
    )

    absent = metrics.loc[
        ~metrics["observed"]
    ]

    assert absent["observations"].eq(0).all()
    assert absent["occupied_bins"].eq(0).all()

    assert absent[
        [
            "brier_score",
            "log_loss",
            "ece",
            "mce",
            "calibration_bias",
        ]
    ].isna().all().all()

    reference = observed.loc[
        observed["model"].eq(
            settings["reference_model"]
        )
    ]

    valid_reference = reference.loc[
        reference["reference_brier_score"].gt(0)
    ]

    assert np.allclose(
        valid_reference["brier_skill_score"],
        0.0,
        rtol=0,
        atol=1e-12,
    )

    empty_bins = reliability.loc[
        reliability["observations"].eq(0)
    ]

    assert empty_bins["weight"].eq(0).all()

    assert empty_bins[
        [
            "mean_probability",
            "observed_frequency",
            "calibration_gap",
        ]
    ].isna().all().all()

    indexed_metrics = metrics.set_index(keys)

    for key, bins in reliability.groupby(
        keys,
        sort=False,
        observed=True,
    ):
        row = indexed_metrics.loc[key]

        assert len(bins) == settings["n_bins"]

        assert bins["observations"].sum() == (
            row["observations"]
        )

        assert bins["positives"].sum() == (
            row["positives"]
        )

        occupied = bins.loc[
            bins["observations"].gt(0)
        ]

        assert len(occupied) == row["occupied_bins"]

        if row["observations"] == 0:
            assert bins["weight"].sum() == 0
            continue

        assert np.isclose(
            bins["weight"].sum(),
            1.0,
        )

        assert np.isclose(
            (
                occupied["weight"]
                * occupied["mean_probability"]
            ).sum(),
            row["mean_probability"],
        )

        assert np.isclose(
            (
                occupied["weight"]
                * occupied["observed_frequency"]
            ).sum(),
            row["positive_rate"],
        )

        assert np.isclose(
            (
                occupied["weight"]
                * occupied["absolute_gap"]
            ).sum(),
            row["ece"],
        )

        assert np.isclose(
            occupied["absolute_gap"].max(),
            row["mce"],
        )

    # Verify identical samples across models.
    group_keys = keys[:-1]

    for _, subset in metrics.groupby(
        group_keys,
        sort=False,
    ):
        assert len(subset) == 3

        for column in [
            "observations",
            "positives",
            "negatives",
            "reference_brier_score",
        ]:
            assert subset[column].nunique(
                dropna=False
            ) == 1

    # Verify complete regime coverage.
    for dimension in DIMENSIONS:
        for model in settings["models"]:
            subset = metrics.loc[
                metrics["scope"].eq("regime")
                & metrics["dimension"].eq(dimension)
                & metrics["model"].eq(model)
            ]

            assert subset["observations"].sum() == (
                len(frame)
            )

            assert subset["positives"].sum() == (
                frame["target"].sum()
            )

    # Brier and Log Loss must aggregate linearly
    # across the chronological folds.
    for model in settings["models"]:
        global_row = metrics.loc[
            metrics["scope"].eq("global")
            & metrics["model"].eq(model)
        ].iloc[0]

        folds = metrics.loc[
            metrics["scope"].eq("fold")
            & metrics["model"].eq(model)
        ]

        assert folds["observations"].sum() == len(frame)

        for column in [
            "brier_score",
            "log_loss",
            "calibration_bias",
        ]:
            weighted = np.average(
                folds[column],
                weights=folds["observations"],
            )

            assert np.isclose(
                weighted,
                global_row[column],
                rtol=0,
                atol=1e-12,
            )

    print("Metric row coverage: PASS")
    print("Reliability row coverage: PASS")
    print("Identical model samples: PASS")
    print("Metric range verification: PASS")
    print("Calibration bias consistency: PASS")
    print("ECE/MCE consistency: PASS")
    print("Empty regime verification: PASS")
    print("Empty bin verification: PASS")
    print("Reference skill verification: PASS")
    print("Fold aggregation verification: PASS")


def compare_models(metrics):
    """Compare LSTM with both frozen references."""

    subset = metrics.loc[
        metrics["scope"].eq("regime")
    ]

    keys = ["dimension", "regime"]

    columns = [
        "brier_score",
        "log_loss",
        "ece",
        "mce",
        "calibration_bias",
    ]

    lstm = subset.loc[
        subset["model"].eq("lstm"),
        [
            *keys,
            "observations",
            "eligible_for_comparison",
            "brier_skill_score",
            *columns,
        ],
    ].copy()

    lstm = lstm.rename(
        columns={
            column: f"{column}_lstm"
            for column in columns
        }
    )

    for model in ["historical", "logistic"]:
        reference = subset.loc[
            subset["model"].eq(model),
            [*keys, *columns],
        ].copy()

        reference = reference.rename(
            columns={
                column: f"{column}_{model}"
                for column in columns
            }
        )

        lstm = lstm.merge(
            reference,
            on=keys,
            validate="one_to_one",
        )

        for column in [
            "brier_score",
            "log_loss",
            "ece",
        ]:
            lstm[f"{column}_gain_vs_{model}"] = (
                lstm[f"{column}_{model}"]
                - lstm[f"{column}_lstm"]
            )

    return lstm


def verify_sources(config):
    settings = config["data"]

    assert sha256(
        Path(settings["reference"])
    ) == settings["expected_sha256"]

    predictive = config["predictive"]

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


def main():
    print("ATR QUANT ML | BUILD 012 H.3 | EXP005")
    print("HISTORICAL CONDITIONAL CALIBRATION")

    config = yaml.safe_load(
        CONFIG.read_text(encoding="utf-8")
    )

    settings = config["calibration"]

    minimum = config["research"][
        "minimum_regime_observations"
    ]

    assert tuple(settings["models"]) == (
        CALIBRATION_MODELS
    )

    assert settings["reference_model"] == "historical"
    assert settings["n_bins"] == 10
    assert settings["binning_method"] == "equal_width"
    assert settings["log_loss_epsilon"] == 1e-15
    assert settings["recalibration"] is False
    assert minimum == 100

    frame = load_dataset(config)

    print("\n===== RESEARCH DATASET =====")
    print("Observations:", len(frame))
    print("Start:", frame.index.min())
    print("End:", frame.index.max())
    print("Positive targets:", int(frame["target"].sum()))
    print("Positive rate:", frame["target"].mean())
    print("Calibration bins:", settings["n_bins"])
    print("Reference model:", settings["reference_model"])

    metrics, reliability = evaluate_research(
        frame,
        settings,
        minimum,
    )

    print("\n===== GLOBAL CALIBRATION =====")

    global_metrics = metrics.loc[
        metrics["scope"].eq("global")
    ]

    display(
        global_metrics,
        DISPLAY_COLUMNS,
    )

    for dimension in DIMENSIONS:
        print(f"\n===== {dimension.upper()} =====")

        subset = metrics.loc[
            metrics["scope"].eq("regime")
            & metrics["dimension"].eq(dimension)
        ]

        display(
            subset,
            [
                "regime",
                "eligible_for_comparison",
                *DISPLAY_COLUMNS,
            ],
        )

    print("\n===== WALK-FORWARD CALIBRATION =====")

    display(
        metrics.loc[
            metrics["scope"].eq("fold")
        ],
        ["fold", *DISPLAY_COLUMNS],
    )

    print("\n===== REGIME X FOLD CALIBRATION =====")

    display(
        metrics.loc[
            metrics["scope"].eq("fold_regime")
        ],
        [
            "fold",
            "dimension",
            "regime",
            "eligible_for_comparison",
            *DISPLAY_COLUMNS,
        ],
    )

    comparisons = compare_models(metrics)

    assert len(comparisons) == 36

    print("\n===== LSTM VS PROBABILISTIC REFERENCES =====")

    display(comparisons)

    eligible = comparisons.loc[
        comparisons["dimension"].eq("composite_regime")
        & comparisons["eligible_for_comparison"]
    ].copy()

    assert len(eligible) == 13

    assert eligible["observations"].sum() == 6325

    print("\n===== ELIGIBLE COMPOSITE REGIMES =====")

    display(
        eligible.sort_values(
            "brier_skill_score",
            ascending=False,
        ),
        [
            "regime",
            "observations",
            "brier_score_lstm",
            "brier_score_historical",
            "brier_score_logistic",
            "brier_skill_score",
            "log_loss_lstm",
            "ece_lstm",
            "calibration_bias_lstm",
        ],
    )

    print("\n===== COMPOSITE RESEARCH SUMMARY =====")

    print("Eligible regimes:", len(eligible))

    print(
        "Positive Brier Skill Score:",
        int(eligible["brier_skill_score"].gt(0).sum()),
    )

    for model in ["historical", "logistic"]:
        for column in [
            "brier_score",
            "log_loss",
            "ece",
        ]:
            gain = f"{column}_gain_vs_{model}"

            print(
                f"LSTM better {column} vs {model}:",
                int(eligible[gain].gt(0).sum()),
            )

    print(
        "LSTM negative calibration bias:",
        int(
            eligible["calibration_bias_lstm"]
            .lt(0).sum()
        ),
    )

    print("\n===== GLOBAL RELIABILITY TABLES =====")

    reliability_columns = [
        "model",
        "bin",
        "lower_bound",
        "upper_bound",
        "observations",
        "positives",
        "weight",
        "mean_probability",
        "observed_frequency",
        "calibration_gap",
    ]

    display(
        reliability.loc[
            reliability["scope"].eq("global")
        ],
        reliability_columns,
    )

    focus = "bear|medium|stress"

    print("\n===== FOCUS REGIME: BEAR MEDIUM STRESS =====")

    display(
        metrics.loc[
            metrics["scope"].eq("regime")
            & metrics["dimension"].eq("composite_regime")
            & metrics["regime"].eq(focus)
        ],
        DISPLAY_COLUMNS,
    )

    print("\n===== FOCUS REGIME WALK-FORWARD =====")

    display(
        metrics.loc[
            metrics["scope"].eq("fold_regime")
            & metrics["dimension"].eq("composite_regime")
            & metrics["regime"].eq(focus)
        ],
        ["fold", *DISPLAY_COLUMNS],
    )

    print("\n===== FOCUS REGIME RELIABILITY =====")

    display(
        reliability.loc[
            reliability["scope"].eq("regime")
            & reliability["dimension"].eq("composite_regime")
            & reliability["regime"].eq(focus)
        ],
        reliability_columns,
    )

    print("\n===== LSTM RELIABILITY BY PRIMARY REGIME =====")

    display(
        reliability.loc[
            reliability["scope"].eq("regime")
            & reliability["model"].eq("lstm")
            & reliability["dimension"].ne("composite_regime")
        ],
        [
            "dimension",
            "regime",
            *reliability_columns,
        ],
    )

    print("\n===== LSTM BRIER SKILL FOLD STABILITY =====")

    subset = metrics.loc[
        metrics["scope"].eq("fold_regime")
        & metrics["dimension"].eq("composite_regime")
        & metrics["model"].eq("lstm")
        & metrics["regime"].isin(eligible["regime"])
    ]

    stability = []

    for regime, group in subset.groupby(
        "regime",
        sort=False,
    ):
        valid = group.loc[
            group["brier_skill_score"].notna()
        ]

        sufficient = valid.loc[
            valid["eligible_for_comparison"]
        ]

        stability.append({
            "regime": regime,
            "observed_folds": int(
                group["observed"].sum()
            ),
            "valid_skill_folds": len(valid),
            "positive_skill_folds": int(
                valid["brier_skill_score"].gt(0).sum()
            ),
            "eligible_folds": len(sufficient),
            "eligible_positive_skill_folds": int(
                sufficient["brier_skill_score"].gt(0).sum()
            ),
            "minimum_fold_skill": (
                valid["brier_skill_score"].min()
            ),
            "maximum_fold_skill": (
                valid["brier_skill_score"].max()
            ),
        })

    display(pd.DataFrame(stability))

    print("\n===== QUALITY VERIFICATION =====")

    validate_results(
        metrics,
        reliability,
        frame,
        settings,
    )

    print("Total calibration metric rows:", len(metrics))
    print("Total reliability rows:", len(reliability))
    print("Eligible composite regimes:", len(eligible))

    print("\n===== FINAL SOURCE INTEGRITY =====")

    verify_sources(config)

    print("Source integrity: PASS")
    print("Probability recalibration: NO")
    print("Model retraining: NO")
    print("Threshold optimization: NO")
    print("Final holdout accessed: NO")
    print("Portfolio optimization: NO")
    print("Label maturity verification: SOURCE CODE ONLY")
    print("Statistical inference: NOT PERFORMED")
    print("Research scope: EXPLORATORY")

    print(
        "\nSTATUS: BUILD 012 H.3 "
        "HISTORICAL CALIBRATION PASSED"
    )


if __name__ == "__main__":
    main()
