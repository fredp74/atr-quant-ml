"""Leakage-aware chronological cross-validation."""

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def purged_walk_forward(
    index: pd.DatetimeIndex,
    label_end: pd.Series,
    n_splits: int = 5,
):
    """Yield expanding training and validation indices."""

    if not index.is_monotonic_increasing:
        raise ValueError("Index must be chronological")

    if not index.is_unique:
        raise ValueError("Duplicate timestamps")

    ends = label_end.reindex(index)

    if ends.isna().any():
        raise ValueError("Missing label end timestamps")

    splitter = TimeSeriesSplit(n_splits=n_splits)

    for train_idx, val_idx in splitter.split(index):

        validation_start = index[val_idx[0]]

        valid_train = (
            ends.iloc[train_idx] < validation_start
        ).to_numpy()

        train_idx = train_idx[valid_train]

        if len(train_idx) == 0:
            raise ValueError("Empty training fold after purge")

        yield train_idx, val_idx


def holdout_split(
    index: pd.DatetimeIndex,
    label_end: pd.Series,
    test_size: float = 0.10,
):
    """Reserve an independent chronological test set."""

    if not 0 < test_size < 1:
        raise ValueError("Invalid test size")

    if not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError("Invalid chronological index")

    split = int(len(index) * (1 - test_size))

    if not 0 < split < len(index):
        raise ValueError("Insufficient observations")

    test_start = index[split]

    ends = label_end.reindex(index)

    if ends.isna().any():
        raise ValueError("Missing label end timestamps")

    train_idx = np.arange(split)

    train_idx = train_idx[
        (ends.iloc[:split] < test_start).to_numpy()
    ]

    test_idx = np.arange(split, len(index))

    if len(train_idx) == 0:
        raise ValueError("Empty development set")

    return train_idx, test_idx
