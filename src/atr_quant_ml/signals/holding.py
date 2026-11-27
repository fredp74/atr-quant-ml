"""Causal minimum holding period for long-only strategies."""

from numbers import Integral

import numpy as np
import pandas as pd


def minimum_holding_signals(
    signals: pd.Series,
    min_holding_period: int = 5,
    initial_position: int = 0,
    initial_holding_age: int = 0,
) -> pd.Series:
    """Enforce a minimum number of invested observations.

    The entry observation counts as the first holding period.

    Exit is allowed only after the minimum number of
    invested observations has been completed.

    Blocked exit requests are not queued.

    Input timestamps are preserved. Execution alignment
    and terminal liquidation are handled separately.

    Final state is stored in Series attrs for chronological
    chunk processing.
    """

    if not isinstance(signals, pd.Series):
        raise TypeError("Expected a pandas Series")

    if signals.empty:
        raise ValueError("No signals")

    if not signals.index.is_unique:
        raise ValueError("Duplicate timestamps")

    if not signals.index.is_monotonic_increasing:
        raise ValueError("Unsorted timestamps")

    if (
        isinstance(min_holding_period, bool)
        or not isinstance(min_holding_period, Integral)
        or min_holding_period < 1
    ):
        raise ValueError("Invalid minimum holding period")

    if initial_position not in (0, 1):
        raise ValueError("Invalid initial position")

    if (
        isinstance(initial_holding_age, bool)
        or not isinstance(initial_holding_age, Integral)
        or initial_holding_age < 0
    ):
        raise ValueError("Invalid initial holding age")

    if initial_position == 0 and initial_holding_age != 0:
        raise ValueError("Cash position must have zero age")

    if initial_position == 1 and initial_holding_age < 1:
        raise ValueError("Long position must have positive age")

    values = signals.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite signals")

    if not np.isin(values, [0, 1]).all():
        raise ValueError("Signals must be binary")

    output = np.empty(len(values), dtype=np.int8)

    position = int(initial_position)
    holding_age = int(initial_holding_age)

    for i, signal in enumerate(values):

        if position == 0:

            if signal == 1:
                position = 1
                holding_age = 1

        else:

            if (
                signal == 0
                and holding_age >= min_holding_period
            ):
                position = 0
                holding_age = 0

            else:
                holding_age += 1

        output[i] = position

    result = pd.Series(
        output,
        index=signals.index,
        name="signal",
    )

    result.attrs["final_position"] = position
    result.attrs["final_holding_age"] = holding_age

    return result
