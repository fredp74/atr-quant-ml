"""Regression tests for EXP005 calibration diagnostics."""

import numpy as np
import pandas as pd
import pytest

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
)

from atr_quant_ml.regimes.calibration import (
    reliability_table,
    calibration_metrics,
    evaluate_calibration_models,
    evaluate_calibration_by_regime,
)


def test_perfect_predictions():
    result = calibration_metrics(
        [0, 1, 0, 1],
        [0, 1, 0, 1],
    )

    assert result["brier_score"] == 0.0
    assert result["ece"] == 0.0
    assert result["mce"] == 0.0
    assert result["calibration_bias"] == 0.0
    assert result["log_loss"] < 1e-12


def test_completely_wrong_predictions():
    result = calibration_metrics(
        [0, 1],
        [1, 0],
    )

    assert result["brier_score"] == 1.0
    assert result["ece"] == 1.0
    assert result["mce"] == 1.0
    assert np.isfinite(result["log_loss"])
    assert result["log_loss"] > 30.0


def test_constant_balanced_probability():
    result = calibration_metrics(
        [0, 1, 0, 1],
        [0.5] * 4,
    )

    assert result["brier_score"] == 0.25
    assert result["ece"] == 0.0
    assert result["mce"] == 0.0
    assert result["occupied_bins"] == 1
    assert result["log_loss"] == pytest.approx(
        np.log(2.0)
    )


def test_calibration_bias_negative():
    result = calibration_metrics(
        [1, 1, 0, 1],
        [0.5] * 4,
    )

    assert result["calibration_bias"] == -0.25
    assert result["ece"] == 0.25


def test_calibration_bias_positive():
    result = calibration_metrics(
        [0, 0, 0, 1],
        [0.5] * 4,
    )

    assert result["calibration_bias"] == 0.25


def test_brier_skill_positive():
    result = calibration_metrics(
        [0, 1],
        [0.2, 0.8],
        reference_probabilities=[0.5, 0.5],
    )

    assert result["brier_skill_score"] == pytest.approx(
        0.84
    )


def test_brier_skill_negative():
    result = calibration_metrics(
        [0, 1],
        [0.8, 0.2],
        reference_probabilities=[0.5, 0.5],
    )

    assert result["brier_skill_score"] == pytest.approx(
        -1.56
    )


def test_reference_model_skill_zero():
    result = calibration_metrics(
        [0, 1],
        [0.4, 0.4],
        reference_probabilities=[0.4, 0.4],
    )

    assert result["brier_skill_score"] == 0.0


def test_zero_reference_brier():
    result = calibration_metrics(
        [0, 1],
        [0.5, 0.5],
        reference_probabilities=[0, 1],
    )

    assert result["reference_brier_score"] == 0.0
    assert np.isnan(result["brier_skill_score"])


def test_no_reference():
    result = calibration_metrics(
        [0, 1],
        [0.5, 0.5],
    )

    assert np.isnan(result["reference_brier_score"])
    assert np.isnan(result["brier_skill_score"])


def test_empty_sample():
    result = calibration_metrics([], [])

    assert result["observations"] == 0
    assert result["occupied_bins"] == 0

    for metric in [
        "brier_score",
        "log_loss",
        "ece",
        "mce",
        "calibration_bias",
    ]:
        assert np.isnan(result[metric])


def test_single_class_sample():
    result = calibration_metrics(
        [1, 1, 1],
        [0.8, 0.8, 0.8],
    )

    assert not result["both_classes_present"]
    assert result["brier_score"] == pytest.approx(0.04)
    assert result["ece"] == pytest.approx(0.2)


def test_reliability_empty_bins():
    table = reliability_table(
        [0, 1],
        [0.5, 0.5],
    )

    assert len(table) == 10
    assert table["observations"].sum() == 2
    assert table["weight"].sum() == pytest.approx(1.0)

    empty = table.loc[
        table["observations"].eq(0)
    ]

    assert len(empty) == 9
    assert empty["mean_probability"].isna().all()
    assert empty["observed_frequency"].isna().all()


def test_bin_endpoints():
    table = reliability_table(
        [0, 1, 1],
        [0.0, 0.5, 1.0],
    )

    assert table.loc[0, "observations"] == 1
    assert table.loc[5, "observations"] == 1
    assert table.loc[9, "observations"] == 1


def test_bin_boundaries():
    edges = np.linspace(0.0, 1.0, 11)

    table = reliability_table(
        np.zeros(11),
        edges,
    )

    assert table["observations"].tolist() == (
        [1] * 9 + [2]
    )


def test_weighted_ece():
    result = calibration_metrics(
        [0, 0, 1, 1],
        [0.2, 0.2, 0.2, 0.8],
    )

    expected = (
        0.75 * abs(0.2 - 1.0 / 3.0)
        + 0.25 * abs(0.8 - 1.0)
    )

    assert result["ece"] == pytest.approx(expected)
    assert result["mce"] == pytest.approx(0.2)


def test_ece_bounds():
    rng = np.random.default_rng(42)

    y = rng.integers(0, 2, 1000)
    p = rng.random(1000)

    result = calibration_metrics(y, p)

    assert abs(result["calibration_bias"]) <= (
        result["ece"] + 1e-12
    )

    assert result["ece"] <= result["mce"] + 1e-12


def test_sklearn_metric_equivalence():
    rng = np.random.default_rng(42)

    y = rng.integers(0, 2, 1000)
    p = rng.uniform(0.01, 0.99, 1000)

    result = calibration_metrics(y, p)

    assert result["brier_score"] == pytest.approx(
        brier_score_loss(y, p)
    )

    assert result["log_loss"] == pytest.approx(
        log_loss(y, p, labels=[0, 1])
    )


@pytest.mark.parametrize(
    "targets,probabilities",
    [
        ([0, 1], [0.5]),
        ([0, 2], [0.5, 0.5]),
        ([0, np.nan], [0.5, 0.5]),
        ([0, 1], [np.nan, 0.5]),
        ([0, 1], [np.inf, 0.5]),
        ([0, 1], [-0.1, 0.5]),
        ([0, 1], [0.5, 1.1]),
        ([[0, 1]], [[0.5, 0.5]]),
    ],
)
def test_invalid_inputs(targets, probabilities):
    with pytest.raises(ValueError):
        calibration_metrics(
            targets,
            probabilities,
        )


@pytest.mark.parametrize(
    "n_bins",
    [0, 1, -1, 2.5, True],
)
def test_invalid_bin_count(n_bins):
    with pytest.raises(ValueError):
        calibration_metrics(
            [0, 1],
            [0.5, 0.5],
            n_bins=n_bins,
        )


@pytest.mark.parametrize(
    "epsilon",
    [0, -0.1, 0.5, 1, np.nan, np.inf, 1e-30],
)
def test_invalid_epsilon(epsilon):
    with pytest.raises(ValueError):
        calibration_metrics(
            [0, 1],
            [0.5, 0.5],
            epsilon=epsilon,
        )


def test_invalid_reference_length():
    with pytest.raises(ValueError):
        calibration_metrics(
            [0, 1],
            [0.5, 0.5],
            reference_probabilities=[0.5],
        )


@pytest.fixture
def sample_frame():
    return pd.DataFrame({
        "target": [0, 1, 0, 1],
        "historical": [0.5] * 4,
        "logistic": [0.3, 0.7, 0.4, 0.6],
        "lstm": [0.2, 0.8, 0.3, 0.7],
        "trend": ["bull", "bull", "bear", "bear"],
    })


def test_model_evaluation(sample_frame):
    result = evaluate_calibration_models(
        sample_frame
    )

    assert len(result) == 3
    assert result["observations"].eq(4).all()

    indexed = result.set_index("model")

    assert indexed.loc[
        "historical", "brier_skill_score"
    ] == 0.0

    assert indexed.loc[
        "lstm", "brier_score"
    ] < indexed.loc[
        "logistic", "brier_score"
    ]


def test_missing_model_column(sample_frame):
    with pytest.raises(ValueError):
        evaluate_calibration_models(
            sample_frame.drop(columns="lstm")
        )


def test_regime_evaluation(sample_frame):
    result = evaluate_calibration_by_regime(
        sample_frame,
        "trend",
        ["bull", "sideways", "bear"],
        minimum_observations=2,
    )

    assert len(result) == 9

    lstm = result.loc[
        result["model"].eq("lstm")
    ]

    assert lstm["observations"].sum() == 4
    assert lstm["observed"].sum() == 2
    assert lstm["eligible_for_comparison"].sum() == 2


def test_absent_regime(sample_frame):
    result = evaluate_calibration_by_regime(
        sample_frame,
        "trend",
        ["bull", "sideways", "bear"],
    )

    absent = result.loc[
        result["regime"].eq("sideways")
    ]

    assert len(absent) == 3
    assert absent["observations"].eq(0).all()
    assert absent["brier_score"].isna().all()
    assert not absent["observed"].any()


def test_minimum_sample_filter(sample_frame):
    result = evaluate_calibration_by_regime(
        sample_frame,
        "trend",
        ["bull", "bear"],
        minimum_observations=3,
    )

    assert not result["eligible_for_comparison"].any()
    assert result["brier_score"].notna().all()


def test_unknown_regime(sample_frame):
    with pytest.raises(ValueError):
        evaluate_calibration_by_regime(
            sample_frame,
            "trend",
            ["bull"],
        )


def test_missing_regime_label(sample_frame):
    frame = sample_frame.copy()
    frame.loc[0, "trend"] = None

    with pytest.raises(ValueError):
        evaluate_calibration_by_regime(
            frame,
            "trend",
            ["bull", "bear"],
        )


def test_duplicate_regime_states(sample_frame):
    with pytest.raises(ValueError):
        evaluate_calibration_by_regime(
            sample_frame,
            "trend",
            ["bull", "bull", "bear"],
        )


def test_single_class_regime_not_eligible(sample_frame):
    frame = sample_frame.copy()
    frame["target"] = 1

    result = evaluate_calibration_by_regime(
        frame,
        "trend",
        ["bull", "bear"],
        minimum_observations=2,
    )

    assert result["minimum_sample_met"].all()
    assert not result["eligible_for_comparison"].any()
    assert result["brier_score"].notna().all()


def test_input_frame_not_modified(sample_frame):
    original = sample_frame.copy(deep=True)

    evaluate_calibration_models(sample_frame)

    evaluate_calibration_by_regime(
        sample_frame,
        "trend",
        ["bull", "bear"],
    )

    pd.testing.assert_frame_equal(
        sample_frame,
        original,
    )


def test_decimal_bin_boundaries():
    probabilities = [
        0.0, 0.1, 0.2, 0.3, 0.4,
        0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
    ]

    table = reliability_table(
        np.zeros(11),
        probabilities,
    )

    assert table["observations"].tolist() == (
        [1] * 9 + [2]
    )


def test_adjacent_bin_boundary_values():
    boundary = 0.3

    probabilities = [
        np.nextafter(boundary, 0.0),
        boundary,
        np.nextafter(boundary, 1.0),
    ]

    table = reliability_table(
        [0, 1, 1],
        probabilities,
    )

    assert table.loc[2, "observations"] == 1
    assert table.loc[3, "observations"] == 2
