"""Unified causal long-only signal policies."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from .hysteresis import hysteresis_signals
from .persistence import persistence_signals
from .holding import minimum_holding_signals


@dataclass(frozen=True)
class SignalPolicy:
    """Immutable configuration for a signal policy."""

    entry_threshold: float = 0.60
    exit_threshold: float | None = None

    entry_confirmation: int = 1
    exit_confirmation: int = 1

    min_holding_period: int = 1

    def __post_init__(self):

        if not 0 <= self.entry_threshold <= 1:
            raise ValueError("Invalid entry threshold")

        if self.exit_threshold is not None:
            if not (
                0 <= self.exit_threshold
                < self.entry_threshold <= 1
            ):
                raise ValueError("Invalid exit threshold")

        for name in (
            "entry_confirmation",
            "exit_confirmation",
            "min_holding_period",
        ):
            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < 1
            ):
                raise ValueError(f"Invalid {name}")


def apply_signal_policy(
    probabilities: pd.Series,
    policy: SignalPolicy | None = None,
) -> pd.DataFrame:
    """Apply a causal signal policy from an initial cash state.

    Processing order:

    1. Threshold or hysteresis.
    2. Signal persistence.
    3. Minimum holding period.

    Input timestamps are preserved.

    No execution shift or terminal liquidation is applied.
    """

    if policy is None:
        policy = SignalPolicy()

    if not isinstance(policy, SignalPolicy):
        raise TypeError("Expected SignalPolicy")

    if not isinstance(probabilities, pd.Series):
        raise TypeError("Expected a pandas Series")

    if probabilities.empty:
        raise ValueError("No probabilities")

    if not probabilities.index.is_unique:
        raise ValueError("Duplicate timestamps")

    if not probabilities.index.is_monotonic_increasing:
        raise ValueError("Unsorted timestamps")

    values = probabilities.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite probabilities")

    if ((values < 0) | (values > 1)).any():
        raise ValueError("Probabilities outside [0, 1]")

    if policy.exit_threshold is None:

        raw = (
            probabilities.astype(float)
            >= policy.entry_threshold
        ).astype(np.int8)

    else:

        raw = hysteresis_signals(
            probabilities,
            entry_threshold=policy.entry_threshold,
            exit_threshold=policy.exit_threshold,
        )

    confirmed = persistence_signals(
        raw,
        entry_confirmation=policy.entry_confirmation,
        exit_confirmation=policy.exit_confirmation,
    )

    position = minimum_holding_signals(
        confirmed,
        min_holding_period=policy.min_holding_period,
    )

    return pd.DataFrame(
        {
            "probability": values,
            "raw_signal": raw.to_numpy(),
            "confirmed_signal": confirmed.to_numpy(),
            "position": position.to_numpy(),
        },
        index=probabilities.index,
    )
