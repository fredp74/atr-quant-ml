"""Tests for frozen predictive data alignment."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.regimes.predictive_data import (
    MODELS,
    align_frozen_predictions,
    load_frozen_predictions,
)


@pytest.fixture
def predictions():
    index = pd.bdate_range(
        "2020-01-01",
        periods=5,
        name="Date",
    )

    return pd.DataFrame(
        {
            "majority": [1.0] * 5,
            "historical": [0.6] * 5,
            "logistic": [0.3, 0.4, 0.6, 0.7, 0.8],
            "lstm": [0.4, 0.5, 0.6, 0.7, 0.8],
            "target": [0, 0, 1, 1, 1],
            "forward_return": [
                -0.02, -0.01, 0.01, 0.02, 0.03
            ],
            "prediction_fold": [2] * 5,
        },
        index=index,
    )


@pytest.fixture
def market(predictions):
    return pd.DataFrame(
        {
            "source_date": predictions.index[:-1],
            "fold": [2] * 4,
            "probability": [0.4, 0.5, 0.6, 0.7],
            "asset_return": [0.01, -0.01, 0.02, 0.0],
            "trend_regime": ["bull"] * 4,
        },
        index=predictions.index[1:],
    )


def test_alignment_count(market, predictions):
    result = align_frozen_predictions(
        market, predictions
    )
    assert len(result) == len(market)


def test_alignment_index(market, predictions):
    result = align_frozen_predictions(
        market, predictions
    )
    pd.testing.assert_index_equal(
        result.index, market.index
    )


def test_source_date_alignment(market, predictions):
    result = align_frozen_predictions(
        market, predictions
    )
    assert result["lstm"].tolist() == [
        0.4, 0.5, 0.6, 0.7
    ]


def test_target_alignment(market, predictions):
    result = align_frozen_predictions(
        market, predictions
    )
    assert result["target"].tolist() == [0, 0, 1, 1]


def test_forward_return_alignment(market, predictions):
    result = align_frozen_predictions(
        market, predictions
    )
    assert result["forward_return"].tolist() == [
        -0.02, -0.01, 0.01, 0.02
    ]


def test_all_models_retained(market, predictions):
    result = align_frozen_predictions(
        market, predictions
    )
    assert set(MODELS).issubset(result.columns)


def test_regime_preserved(market, predictions):
    result = align_frozen_predictions(
        market, predictions
    )
    pd.testing.assert_series_equal(
        result["trend_regime"],
        market["trend_regime"],
    )


def test_inputs_unchanged(market, predictions):
    original_market = market.copy(deep=True)
    original_predictions = predictions.copy(deep=True)

    align_frozen_predictions(market, predictions)

    pd.testing.assert_frame_equal(
        market, original_market
    )
    pd.testing.assert_frame_equal(
        predictions, original_predictions
    )


def test_probability_mismatch(market, predictions):
    market.iloc[
        0, market.columns.get_loc("probability")
    ] = 0.9

    with pytest.raises(ValueError, match="probability mismatch"):
        align_frozen_predictions(market, predictions)


def test_fold_mismatch(market, predictions):
    market["fold"] = 3

    with pytest.raises(ValueError, match="fold mismatch"):
        align_frozen_predictions(market, predictions)


def test_noncausal_source(market, predictions):
    market["source_date"] = market.index

    with pytest.raises(ValueError, match="Non-causal"):
        align_frozen_predictions(market, predictions)


def test_unmatched_source(market, predictions):
    market["source_date"] = pd.bdate_range(
        "2019-01-01", periods=4
    )

    with pytest.raises(ValueError, match="Unmatched"):
        align_frozen_predictions(market, predictions)


def test_duplicate_source(market, predictions):
    market["source_date"] = market["source_date"].iloc[0]

    with pytest.raises(ValueError, match="Duplicate"):
        align_frozen_predictions(market, predictions)


def test_duplicate_prediction_dates(market, predictions):
    predictions = pd.concat(
        [predictions, predictions.iloc[[-1]]]
    )

    with pytest.raises(ValueError, match="Duplicate"):
        align_frozen_predictions(market, predictions)


def test_unsorted_predictions(market, predictions):
    with pytest.raises(ValueError, match="chronological"):
        align_frozen_predictions(
            market, predictions.iloc[::-1]
        )


def test_unsorted_market(market, predictions):
    with pytest.raises(ValueError, match="chronological"):
        align_frozen_predictions(
            market.iloc[::-1], predictions
        )


@pytest.mark.parametrize(
    "value", [-0.1, 1.1, np.inf, -np.inf, np.nan]
)
def test_invalid_probability(
    market, predictions, value
):
    predictions.iloc[
        0, predictions.columns.get_loc("lstm")
    ] = value

    with pytest.raises(ValueError):
        align_frozen_predictions(market, predictions)


@pytest.mark.parametrize("value", [-1, 2, np.nan])
def test_invalid_target(market, predictions, value):
    predictions["target"] = predictions[
        "target"
    ].astype(float)

    predictions.iloc[
        0, predictions.columns.get_loc("target")
    ] = value

    with pytest.raises(ValueError):
        align_frozen_predictions(market, predictions)


def test_target_return_mismatch(market, predictions):
    predictions["target"] = 1

    with pytest.raises(ValueError, match="inconsistency"):
        align_frozen_predictions(market, predictions)


def test_missing_prediction_column(market, predictions):
    predictions = predictions.drop(columns="logistic")

    with pytest.raises(ValueError, match="Missing"):
        align_frozen_predictions(market, predictions)


def test_missing_market_column(market, predictions):
    market = market.drop(columns="source_date")

    with pytest.raises(ValueError, match="Missing"):
        align_frozen_predictions(market, predictions)


def test_column_collision(market, predictions):
    market["target"] = 0

    with pytest.raises(ValueError, match="collision"):
        align_frozen_predictions(market, predictions)


@pytest.mark.parametrize(
    "value", [-1, np.nan, np.inf]
)
def test_invalid_tolerance(
    market, predictions, value
):
    with pytest.raises(ValueError):
        align_frozen_predictions(
            market, predictions, value
        )


def test_zero_forward_return(market, predictions):
    predictions.iloc[
        0, predictions.columns.get_loc("forward_return")
    ] = 0.0

    result = align_frozen_predictions(
        market, predictions
    )

    assert result["target"].iloc[0] == 0


@pytest.fixture
def archive(tmp_path, predictions):
    hashes = {}

    for fold in range(1, 6):
        frame = predictions.drop(
            columns="prediction_fold"
        ).copy()

        frame.index = pd.bdate_range(
            pd.Timestamp("2000-01-01")
            + pd.DateOffset(years=fold),
            periods=len(frame),
            name="Date",
        )

        name = f"fold_{fold}"

        path = tmp_path / f"{name}_predictions.csv"

        frame.to_csv(path)

        hashes[name] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

    return {
        "directory": str(tmp_path),
        "models": list(MODELS),
        "prediction_folds": [1, 2, 3, 4, 5],
        "expected_fold_observations": 5,
        "expected_archive_observations": 25,
        "expected_sha256": hashes,
    }


def test_archive_loading(archive):
    result = load_frozen_predictions(archive)

    assert len(result) == 25
    assert result.index.is_unique
    assert result.index.is_monotonic_increasing

    assert result["prediction_fold"].value_counts(
    ).sort_index().tolist() == [5] * 5


def test_archive_hash_mismatch(archive):
    archive["expected_sha256"]["fold_1"] = "invalid"

    with pytest.raises(ValueError, match="SHA256"):
        load_frozen_predictions(archive)


def test_archive_modified_file(archive):
    from pathlib import Path

    path = (
        Path(archive["directory"])
        / "fold_1_predictions.csv"
    )

    with path.open("a", encoding="utf-8") as file:
        file.write("\n")

    with pytest.raises(ValueError, match="SHA256"):
        load_frozen_predictions(archive)


def test_archive_fold_size(archive):
    archive["expected_fold_observations"] = 6

    with pytest.raises(ValueError, match="fold size"):
        load_frozen_predictions(archive)


def test_archive_total_size(archive):
    archive["expected_archive_observations"] = 26

    with pytest.raises(ValueError, match="archive size"):
        load_frozen_predictions(archive)


def test_archive_model_configuration(archive):
    archive["models"] = ["lstm"]

    with pytest.raises(ValueError, match="model"):
        load_frozen_predictions(archive)


def test_archive_fold_configuration(archive):
    archive["prediction_folds"] = [2, 3, 4, 5]

    with pytest.raises(ValueError, match="folds"):
        load_frozen_predictions(archive)
