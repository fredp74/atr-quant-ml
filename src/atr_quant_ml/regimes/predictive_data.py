"""Frozen predictive data alignment for market regime research.

ATR Quant ML
BUILD 012 - EXP005
AlgoTradingResearch.com
"""

from pathlib import Path
import hashlib

import numpy as np
import pandas as pd


MODELS = (
    "majority",
    "historical",
    "logistic",
    "lstm",
)

PREDICTION_COLUMNS = (
    "Date",
    *MODELS,
    "target",
    "forward_return",
)


def _sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def _validate_index(index):
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("Expected DatetimeIndex")

    if len(index) == 0:
        raise ValueError("Empty index")

    if index.hasnans:
        raise ValueError("Missing timestamps")

    if not index.is_unique:
        raise ValueError("Duplicate timestamps")

    if not index.is_monotonic_increasing:
        raise ValueError("Non-chronological index")


def _validate_prediction_values(frame):
    required = [
        *MODELS,
        "target",
        "forward_return",
    ]

    if not set(required).issubset(frame.columns):
        raise ValueError("Missing prediction columns")

    if frame[required].isna().any().any():
        raise ValueError("Missing prediction values")

    for model in MODELS:
        values = frame[model].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError("Non-finite probabilities")

        if ((values < 0) | (values > 1)).any():
            raise ValueError("Probabilities outside [0, 1]")

    if not frame["target"].isin([0, 1]).all():
        raise ValueError("Non-binary target")

    returns = frame["forward_return"].to_numpy(
        dtype=float
    )

    if not np.isfinite(returns).all():
        raise ValueError("Non-finite forward returns")

    if (returns <= -1).any():
        raise ValueError("Invalid forward returns")

    expected = (returns > 0).astype(int)

    if not np.array_equal(
        expected,
        frame["target"].to_numpy(dtype=float),
    ):
        raise ValueError("Target/return inconsistency")


def load_frozen_predictions(config):
    """Load and verify archived EXP003 predictions."""

    directory = Path(config["directory"])

    if tuple(config["models"]) != MODELS:
        raise ValueError("Unexpected model configuration")

    folds = config["prediction_folds"]

    if list(folds) != [1, 2, 3, 4, 5]:
        raise ValueError("Unexpected prediction folds")

    frames = []
    fingerprints = {}

    for fold in folds:
        name = f"fold_{fold}"

        path = directory / f"{name}_predictions.csv"

        digest = _sha256(path)

        if digest != config["expected_sha256"][name]:
            raise ValueError(
                f"SHA256 mismatch: {path}"
            )

        fingerprints[path] = digest

        frame = pd.read_csv(path)

        if set(frame.columns) != set(PREDICTION_COLUMNS):
            raise ValueError(
                f"Unexpected prediction schema: {path}"
            )

        if len(frame) != config[
            "expected_fold_observations"
        ]:
            raise ValueError("Unexpected fold size")

        frame["Date"] = pd.to_datetime(
            frame["Date"],
            errors="raise",
        )

        frame = frame.set_index("Date")

        _validate_index(frame.index)
        _validate_prediction_values(frame)

        frame["target"] = frame["target"].astype(int)
        frame["prediction_fold"] = fold

        frames.append(frame)

    predictions = pd.concat(frames)

    _validate_index(predictions.index)

    if len(predictions) != config[
        "expected_archive_observations"
    ]:
        raise ValueError("Unexpected archive size")

    for path, digest in fingerprints.items():
        if _sha256(path) != digest:
            raise ValueError(
                f"Source changed during loading: {path}"
            )

    return predictions


def align_frozen_predictions(
    market,
    predictions,
    probability_tolerance=1e-10,
):
    """Align predictions using source dates, not execution dates."""

    if not isinstance(market, pd.DataFrame):
        raise TypeError("Expected market DataFrame")

    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("Expected prediction DataFrame")

    _validate_index(market.index)
    _validate_index(predictions.index)

    _validate_prediction_values(predictions)

    required = {
        "source_date",
        "fold",
        "probability",
    }

    if not required.issubset(market.columns):
        raise ValueError("Missing market columns")

    if "prediction_fold" not in predictions.columns:
        raise ValueError("Missing prediction fold")

    if not np.isfinite(probability_tolerance):
        raise ValueError("Invalid probability tolerance")

    if probability_tolerance < 0:
        raise ValueError("Negative probability tolerance")

    if market[list(required)].isna().any().any():
        raise ValueError("Missing market alignment values")

    source_dates = pd.DatetimeIndex(
        pd.to_datetime(
            market["source_date"],
            errors="raise",
        )
    )

    _validate_index(source_dates)

    if not (source_dates < market.index).all():
        raise ValueError("Non-causal source dates")

    if not source_dates.isin(predictions.index).all():
        raise ValueError("Unmatched prediction dates")

    aligned = predictions.reindex(source_dates)

    if aligned["prediction_fold"].isna().any():
        raise ValueError("Missing aligned fold")

    if not np.array_equal(
        aligned["prediction_fold"].to_numpy(),
        market["fold"].to_numpy(),
    ):
        raise ValueError("Prediction fold mismatch")

    reference = market["probability"].to_numpy(
        dtype=float
    )

    if not np.isfinite(reference).all():
        raise ValueError("Non-finite reference probabilities")

    if ((reference < 0) | (reference > 1)).any():
        raise ValueError("Invalid reference probabilities")

    if not np.allclose(
        aligned["lstm"].to_numpy(dtype=float),
        reference,
        rtol=0,
        atol=probability_tolerance,
    ):
        raise ValueError("LSTM probability mismatch")

    columns = [
        *MODELS,
        "target",
        "forward_return",
        "prediction_fold",
    ]

    if set(columns).intersection(market.columns):
        raise ValueError("Prediction column collision")

    result = market.copy()

    for column in columns:
        result[column] = aligned[column].to_numpy()

    return result
