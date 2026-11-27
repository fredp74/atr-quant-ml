"""Causal signal persistence for long-only strategies."""

from numbers import Integral

import numpy as np
import pandas as pd


def persistence_signals(
    signals: pd.Series,
    entry_confirmation: int = 3,
    exit_confirmation: int = 1,
    initial_position: int = 0,
    initial_pending_count: int = 0,
) -> pd.Series:
    """Require consecutive signals before changing position.

    Entry and exit confirmation periods are independent.

    The position changes on the confirmation observation,
    never retroactively.

    Input timestamps are preserved. Execution alignment
    and terminal liquidation are handled separately.

    Final state is available in the returned Series attrs
    for chronological chunk processing.
    """

    if not isinstance(signals, pd.Series):
        raise TypeError("Expected a pandas Series")

    if signals.empty:
        raise ValueError("No signals")

    if not signals.index.is_unique:
        raise ValueError("Duplicate timestamps")

    if not signals.index.is_monotonic_increasing:
        raise ValueError("Unsorted timestamps")

    for name, value in (
        ("entry_confirmation", entry_confirmation),
        ("exit_confirmation", exit_confirmation),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < 1
        ):
            raise ValueError(f"Invalid {name}")

    if initial_position not in (0, 1):
        raise ValueError("Invalid initial position")

    if (
        isinstance(initial_pending_count, bool)
        or not isinstance(initial_pending_count, Integral)
        or initial_pending_count < 0
    ):
        raise ValueError("Invalid pending count")

    limit = (
        entry_confirmation
        if initial_position == 0
        else exit_confirmation
    )

    if initial_pending_count >= limit:
        raise ValueError("Pending count exceeds state limit")

    values = signals.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite signals")

    if not np.isin(values, [0, 1]).all():
        raise ValueError("Signals must be binary")

    output = np.empty(len(values), dtype=np.int8)

    position = int(initial_position)
    pending_count = int(initial_pending_count)

    for i, signal in enumerate(values):

        if signal == position:
            pending_count = 0

        else:
            pending_count += 1

            required = (
                entry_confirmation
                if position == 0
                else exit_confirmation
            )

            if pending_count >= required:
                position = int(signal)
                pending_count = 0

        output[i] = position

    result = pd.Series(
        output,
        index=signals.index,
        name="signal",
    )

    result.attrs["final_position"] = position
    result.attrs["final_pending_count"] = pending_count

    return result
