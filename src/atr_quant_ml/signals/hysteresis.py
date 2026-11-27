"""Deterministic long-only signal hysteresis."""

import numpy as np
import pandas as pd


def hysteresis_signals(
    probabilities: pd.Series,
    entry_threshold: float = 0.60,
    exit_threshold: float = 0.45,
    initial_position: int = 0,
) -> pd.Series:
    """Convert probabilities into causal long-only signals.

    Enter long when probability >= entry_threshold.
    Exit long when probability <= exit_threshold.
    Otherwise preserve the current position.

    Signals retain the input timestamps. Execution alignment
    must be handled separately by the backtesting engine.

    No terminal liquidation is performed by this function.
    """

    if not isinstance(probabilities, pd.Series):
        raise TypeError("Expected a pandas Series")

    if probabilities.empty:
        raise ValueError("No probabilities")

    if not probabilities.index.is_unique:
        raise ValueError("Duplicate timestamps")

    if not probabilities.index.is_monotonic_increasing:
        raise ValueError("Unsorted timestamps")

    if not (
        0 <= exit_threshold < entry_threshold <= 1
    ):
        raise ValueError("Invalid hysteresis thresholds")

    if initial_position not in (0, 1):
        raise ValueError("Invalid initial position")

    values = probabilities.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite probabilities")

    if ((values < 0) | (values > 1)).any():
        raise ValueError("Probabilities outside [0, 1]")

    signals = np.empty(len(values), dtype=np.int8)

    position = int(initial_position)

    for i, probability in enumerate(values):

        if position == 0:
            if probability >= entry_threshold:
                position = 1

        elif probability <= exit_threshold:
            position = 0

        signals[i] = position

    return pd.Series(
        signals,
        index=probabilities.index,
        name="signal",
    )
