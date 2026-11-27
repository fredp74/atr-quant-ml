"""Relative-volume feature engineering."""

import numpy as np
import pandas as pd

from .technical import build_features


def build_stationary_features(
    df: pd.DataFrame,
    volume_reference: int = 400,
) -> pd.DataFrame:
    """Replace raw volume levels with relative log volumes."""

    if volume_reference < 2:
        raise ValueError("Invalid volume reference")

    df = df.sort_index()

    if (df["Volume"] < 0).any():
        raise ValueError("Negative volume")

    features = build_features(df).copy()

    reference = (
        df["Volume"]
        .rolling(volume_reference)
        .mean()
    )

    reference = reference.where(reference > 0)
    reference = reference.reindex(features.index)

    volume_columns = [
        col for col in features.columns
        if col.startswith("volume_")
    ]

    if len(volume_columns) != 23:
        raise ValueError("Expected 23 volume features")

    for col in volume_columns:
        average = features[col].where(
            features[col] > 0
        )

        features[col] = np.log(
            average / reference
        )

    return features.replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()
