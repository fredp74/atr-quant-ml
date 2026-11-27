"""Tests for conditional predictive performance."""

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.regimes.predictive import (
    classification_metrics,
    evaluate_models,
    evaluate_by_regime,
    evaluate_by_fold,
)


def metrics(y, p, threshold=0.50):
    return classification_metrics(
        pd.Series(y),
        pd.Series(p),
        threshold=threshold,
    )


def test_perfect_classifier():
    result = metrics(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )

    for name in [
        "accuracy",
        "balanced_accuracy",
        "roc_auc",
        "mcc",
        "precision",
        "recall",
        "specificity",
        "f1",
    ]:
        assert result[name] == pytest.approx(1.0)


def test_inverted_classifier():
    result = metrics(
        [0, 0, 1, 1],
        [0.9, 0.8, 0.2, 0.1],
    )

    assert result["accuracy"] == 0
    assert result["balanced_accuracy"] == 0
    assert result["roc_auc"] == 0
    assert result["mcc"] == pytest.approx(-1)


def test_always_up():
    result = metrics(
        [0, 1, 1, 1],
        [1.0] * 4,
    )

    assert result["accuracy"] == 0.75
    assert result["balanced_accuracy"] == 0.50
    assert result["roc_auc"] == 0.50
    assert result["mcc"] == 0
    assert result["precision"] == 0.75
    assert result["recall"] == 1
    assert result["specificity"] == 0


def test_always_down():
    result = metrics(
        [0, 0, 0, 1],
        [0.0] * 4,
    )

    assert result["accuracy"] == 0.75
    assert result["balanced_accuracy"] == 0.50
    assert result["roc_auc"] == 0.50
    assert result["mcc"] == 0
    assert np.isnan(result["precision"])


def test_constant_probability():
    result = metrics(
        [0, 1, 0, 1],
        [0.6] * 4,
    )

    assert result["roc_auc"] == 0.50


def test_threshold_inclusive():
    result = metrics(
        [0, 1],
        [0.49, 0.50],
    )

    assert result["accuracy"] == 1


def test_custom_threshold():
    result = metrics(
        [0, 1],
        [0.59, 0.60],
        threshold=0.60,
    )

    assert result["accuracy"] == 1


def test_confusion_matrix():
    result = metrics(
        [0, 0, 0, 1, 1, 1],
        [0.1, 0.8, 0.2, 0.7, 0.2, 0.9],
    )

    assert result["true_positive"] == 2
    assert result["true_negative"] == 2
    assert result["false_positive"] == 1
    assert result["false_negative"] == 1


def test_accuracy_edge():
    result = metrics(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )

    assert result["accuracy_edge_vs_always_up"] == 0.5
    assert result["auc_edge_vs_random"] == 0.5


def test_observed_majority():
    result = metrics(
        [0, 0, 0, 1],
        [0.6] * 4,
    )

    assert result["always_up_accuracy"] == 0.25
    assert result["observed_majority_accuracy"] == 0.75


@pytest.mark.parametrize("target", [
    [0, 0, 0],
    [1, 1, 1],
])
def test_single_class(target):
    result = metrics(
        target,
        [0.2, 0.5, 0.8],
    )

    assert not result["both_classes_present"]

    for name in [
        "roc_auc",
        "balanced_accuracy",
        "mcc",
    ]:
        assert np.isnan(result[name])


@pytest.mark.parametrize("value", [
    -0.1, 1.1, np.nan, np.inf, -np.inf,
])
def test_invalid_probability(value):
    with pytest.raises(ValueError):
        metrics([0, 1], [0.5, value])


@pytest.mark.parametrize("value", [
    -1, 2, np.nan, np.inf,
])
def test_invalid_target(value):
    with pytest.raises(ValueError):
        metrics([0, value], [0.5, 0.6])


@pytest.mark.parametrize("value", [
    -0.1, 0, 1, 1.1, np.nan, np.inf,
])
def test_invalid_threshold(value):
    with pytest.raises(ValueError):
        metrics(
            [0, 1],
            [0.2, 0.8],
            threshold=value,
        )


def test_empty_sample():
    with pytest.raises(ValueError):
        metrics([], [])


def test_index_mismatch():
    with pytest.raises(ValueError, match="Index"):
        classification_metrics(
            pd.Series([0, 1], index=[1, 2]),
            pd.Series([0.2, 0.8], index=[2, 3]),
        )


def test_duplicate_index():
    with pytest.raises(ValueError, match="Duplicate"):
        classification_metrics(
            pd.Series([0, 1], index=[1, 1]),
            pd.Series([0.2, 0.8], index=[1, 1]),
        )


def test_auc_threshold_independence():
    first = metrics(
        [0, 0, 1, 1],
        [0.2, 0.4, 0.6, 0.8],
        threshold=0.3,
    )

    second = metrics(
        [0, 0, 1, 1],
        [0.2, 0.4, 0.6, 0.8],
        threshold=0.7,
    )

    assert first["roc_auc"] == second["roc_auc"]


@pytest.fixture
def frame():
    return pd.DataFrame(
        {
            "target": [0, 1, 0, 1, 0, 1],
            "majority": [1.0] * 6,
            "historical": [0.6] * 6,
            "logistic": [
                0.2, 0.8, 0.2, 0.8, 0.2, 0.8
            ],
            "lstm": [
                0.3, 0.7, 0.3, 0.7, 0.3, 0.7
            ],
            "trend_regime": [
                "bull", "bull", "bear",
                "bear", "bull", "bull",
            ],
            "prediction_fold": [2, 2, 2, 3, 3, 3],
        },
        index=pd.bdate_range(
            "2020-01-01",
            periods=6,
        ),
    )


def test_all_models(frame):
    result = evaluate_models(frame)

    assert len(result) == 4
    assert result["observations"].eq(6).all()


def test_model_selection(frame):
    result = evaluate_models(
        frame,
        models=["lstm"],
    )

    assert result["model"].tolist() == ["lstm"]


def test_duplicate_models(frame):
    with pytest.raises(ValueError):
        evaluate_models(
            frame,
            models=["lstm", "lstm"],
        )


def test_missing_model(frame):
    with pytest.raises(ValueError):
        evaluate_models(
            frame.drop(columns="lstm")
        )


def test_regime_counts(frame):
    result = evaluate_by_regime(
        frame,
        "trend_regime",
        ["bull", "bear", "sideways"],
        minimum_observations=2,
    )

    assert len(result) == 12

    lstm = result.loc[
        result["model"].eq("lstm")
    ].set_index("regime")

    assert lstm.loc["bull", "observations"] == 4
    assert lstm.loc["bear", "observations"] == 2
    assert lstm.loc["sideways", "observations"] == 0


def test_episode_counts(frame):
    result = evaluate_by_regime(
        frame,
        "trend_regime",
        ["bull", "bear"],
        models=["lstm"],
    ).set_index("regime")

    assert result.loc["bull", "episodes"] == 2
    assert result.loc["bear", "episodes"] == 1


def test_absent_regime(frame):
    result = evaluate_by_regime(
        frame,
        "trend_regime",
        ["bull", "bear", "sideways"],
        models=["lstm"],
    ).set_index("regime")

    row = result.loc["sideways"]

    assert row["observations"] == 0
    assert row["episodes"] == 0
    assert not row["observed"]
    assert np.isnan(row["roc_auc"])
    assert np.isnan(row["accuracy"])


def test_rare_regime_retained(frame):
    result = evaluate_by_regime(
        frame,
        "trend_regime",
        ["bull", "bear"],
        models=["lstm"],
        minimum_observations=3,
    ).set_index("regime")

    assert result.loc["bull", "minimum_sample_met"]
    assert not result.loc["bear", "minimum_sample_met"]
    assert result.loc["bear", "roc_auc"] == 1


def test_unknown_regime(frame):
    with pytest.raises(ValueError, match="Unexpected"):
        evaluate_by_regime(
            frame,
            "trend_regime",
            ["bull"],
        )


def test_missing_regime(frame):
    frame["trend_regime"] = None

    with pytest.raises(ValueError, match="Missing"):
        evaluate_by_regime(
            frame,
            "trend_regime",
            ["bull", "bear"],
        )


@pytest.mark.parametrize("value", [
    0, -1, 1.5, True,
])
def test_invalid_minimum(frame, value):
    with pytest.raises(ValueError):
        evaluate_by_regime(
            frame,
            "trend_regime",
            ["bull", "bear"],
            minimum_observations=value,
        )


def test_unsorted_regime_frame(frame):
    with pytest.raises(ValueError):
        evaluate_by_regime(
            frame.iloc[::-1],
            "trend_regime",
            ["bull", "bear"],
        )


@pytest.mark.parametrize("dtype", [
    "string[python]",
    "string[pyarrow]",
])
def test_nullable_regime_episodes(frame, dtype):
    frame["trend_regime"] = (
        frame["trend_regime"].astype(dtype)
    )

    result = evaluate_by_regime(
        frame,
        "trend_regime",
        ["bull", "bear"],
        models=["lstm"],
    ).set_index("regime")

    assert result.loc["bull", "episodes"] == 2
    assert result.loc["bear", "episodes"] == 1


def test_fold_evaluation(frame):
    result = evaluate_by_fold(frame)

    assert len(result) == 8
    assert result["observations"].eq(3).all()
    assert set(result["fold"]) == {2, 3}


def test_missing_fold(frame):
    with pytest.raises(ValueError):
        evaluate_by_fold(
            frame.drop(columns="prediction_fold")
        )


def test_historical_within_fold_auc(frame):
    frame["historical"] = [
        0.6, 0.6, 0.6, 0.7, 0.7, 0.7
    ]

    result = evaluate_by_fold(
        frame,
        models=["historical"],
    )

    assert result["roc_auc"].eq(0.50).all()


def test_inputs_unchanged(frame):
    original = frame.copy(deep=True)

    evaluate_models(frame)

    evaluate_by_regime(
        frame,
        "trend_regime",
        ["bull", "bear"],
    )

    evaluate_by_fold(frame)

    pd.testing.assert_frame_equal(
        frame,
        original,
    )
