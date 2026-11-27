"""Execution calendar integrity validation."""

import numpy as np
import pandas as pd


def validate_execution_calendar(
    dataset: pd.DataFrame,
    calendar: pd.DatetimeIndex,
) -> dict:
    """Validate prediction-to-execution alignment.

    A single terminal execution outside the prediction
    calendar is permitted when its source is the final
    available prediction.
    """

    if dataset.empty or calendar.empty:
        raise ValueError("Empty calendar")

    if (
        calendar.hasnans
        or not calendar.is_unique
        or not calendar.is_monotonic_increasing
    ):
        raise ValueError("Invalid prediction calendar")

    if (
        dataset.index.hasnans
        or not dataset.index.is_unique
        or not dataset.index.is_monotonic_increasing
    ):
        raise ValueError("Invalid execution calendar")

    source_dates = pd.DatetimeIndex(
        dataset["source_date"]
    )

    if source_dates.hasnans:
        raise ValueError("Missing source timestamps")

    source = calendar.get_indexer(source_dates)
    execution = calendar.get_indexer(dataset.index)

    if (source < 0).any():
        raise ValueError("Missing source predictions")

    if not (source_dates < dataset.index).all():
        raise ValueError("Noncausal execution dates")

    covered = execution >= 0
    missing = np.flatnonzero(~covered)

    if not np.array_equal(
        execution[covered],
        source[covered] + 1,
    ):
        raise ValueError("Unexpected calendar offsets")

    terminal_exception = False

    if len(missing):

        if len(missing) != 1:
            raise ValueError(
                "Multiple missing execution dates"
            )

        if missing[0] != len(dataset) - 1:
            raise ValueError(
                "Missing internal execution date"
            )

        if source[-1] != len(calendar) - 1:
            raise ValueError(
                "Invalid terminal source prediction"
            )

        if dataset.index[-1] <= calendar[-1]:
            raise ValueError(
                "Invalid terminal execution chronology"
            )

        terminal_exception = True

    return {
        "observations": len(dataset),
        "missing_sources": 0,
        "covered_executions": int(covered.sum()),
        "unexpected_offsets": 0,
        "terminal_exception": terminal_exception,
        "terminal_source": str(source_dates[-1]),
        "terminal_execution": str(dataset.index[-1]),
    }
