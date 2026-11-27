"""Frozen EXP003 research dataset and execution fold mapping."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_file(path: Path) -> str:
    """Return SHA256 fingerprint of a file."""

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_research_dataset(config: dict) -> pd.DataFrame:
    """Load execution-aligned observations without holdout data."""

    reference_path = Path(config["reference"])
    prediction_root = Path(config["predictions"])

    if sha256_file(reference_path) != config["expected_sha256"]:
        raise ValueError("Reference SHA256 mismatch")

    reference = pd.read_csv(
        reference_path,
        parse_dates=["Date"],
    ).set_index("Date")

    if len(reference) != config["expected_observations"]:
        raise ValueError("Unexpected reference length")

    if (
        reference.index.hasnans
        or not reference.index.is_unique
        or not reference.index.is_monotonic_increasing
    ):
        raise ValueError("Invalid reference dates")

    parts = []

    for fold in config["folds"]:

        path = prediction_root / (
            f"fold_{fold}_predictions.csv"
        )

        data = pd.read_csv(
            path,
            usecols=["Date", "lstm"],
            parse_dates=["Date"],
        ).set_index("Date")

        if (
            data.empty
            or data.index.hasnans
            or not data.index.is_unique
            or not data.index.is_monotonic_increasing
        ):
            raise ValueError(
                f"Invalid prediction dates: fold {fold}"
            )

        data["fold"] = fold
        parts.append(data)

    predictions = pd.concat(parts)

    if (
        not predictions.index.is_unique
        or not predictions.index.is_monotonic_increasing
    ):
        raise ValueError("Invalid prediction chronology")

    values = predictions["lstm"].to_numpy(dtype=float)

    if (
        not np.isfinite(values).all()
        or ((values < 0) | (values > 1)).any()
    ):
        raise ValueError("Invalid predictions")

    previous = predictions.index[
        predictions.index < reference.index[0]
    ]

    if previous.empty:
        raise ValueError("Missing first source prediction")

    source_dates = pd.DatetimeIndex(
        [previous[-1], *reference.index[:-1]]
    )

    source = predictions.reindex(source_dates)

    if source.isna().any().any():
        raise ValueError("Missing source predictions")

    np.testing.assert_allclose(
        source["lstm"].to_numpy(dtype=float),
        reference["probability"].to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-10,
    )

    result = pd.DataFrame(
        {
            "source_date": source_dates,
            "fold": source["fold"].to_numpy(dtype=int),
            "probability": reference["probability"],
            "asset_return": reference["asset_return"],
        },
        index=reference.index,
    )

    if not result["fold"].is_monotonic_increasing:
        raise ValueError("Invalid execution fold order")

    if set(result["fold"]) != set(config["folds"]):
        raise ValueError("Missing execution folds")

    if not (
        result["source_date"].to_numpy()
        < result.index.to_numpy()
    ).all():
        raise ValueError("Noncausal source dates")

    returns = result["asset_return"].to_numpy(dtype=float)

    if (
        not np.isfinite(returns).all()
        or (returns <= -1).any()
    ):
        raise ValueError("Invalid asset returns")

    return result
