"""Continuous execution across signal policy changes."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from .policy import SignalPolicy, apply_signal_policy
from .holding import minimum_holding_signals


@dataclass(frozen=True)
class PortfolioState:
    """Actual portfolio state at a policy boundary."""

    position: int = 0
    holding_age: int = 0

    def __post_init__(self):

        if (
            isinstance(self.position, bool)
            or not isinstance(self.position, Integral)
            or self.position not in (0, 1)
        ):
            raise ValueError("Invalid portfolio position")

        if (
            isinstance(self.holding_age, bool)
            or not isinstance(self.holding_age, Integral)
            or self.holding_age < 0
        ):
            raise ValueError("Invalid holding age")

        if self.position == 0 and self.holding_age != 0:
            raise ValueError("Cash position requires zero age")

        if self.position == 1 and self.holding_age < 1:
            raise ValueError("Long position requires positive age")


def apply_policy_segment(
    history: pd.Series,
    probabilities: pd.Series,
    policy: SignalPolicy,
    state: PortfolioState | None = None,
) -> tuple[pd.DataFrame, PortfolioState]:
    """Apply a policy to a new chronological segment.

    Historical probabilities reconstruct theoretical
    hysteresis and persistence states.

    Actual position and holding age are inherited
    from the preceding executed segment.

    No historical returns are required.
    """

    if state is None:
        state = PortfolioState()

    if not isinstance(state, PortfolioState):
        raise TypeError("Expected PortfolioState")

    if not isinstance(policy, SignalPolicy):
        raise TypeError("Expected SignalPolicy")

    if not isinstance(history, pd.Series):
        raise TypeError("Expected history Series")

    if not isinstance(probabilities, pd.Series):
        raise TypeError("Expected probabilities Series")

    if probabilities.empty:
        raise ValueError("Empty execution segment")

    if not history.index.is_unique:
        raise ValueError("Duplicate historical timestamps")

    if not history.index.is_monotonic_increasing:
        raise ValueError("Unsorted history")

    if not probabilities.index.is_unique:
        raise ValueError("Duplicate segment timestamps")

    if not probabilities.index.is_monotonic_increasing:
        raise ValueError("Unsorted segment")

    if not history.empty:

        if history.index[-1] >= probabilities.index[0]:
            raise ValueError("History overlaps execution segment")

    combined = pd.concat(
        [history, probabilities]
    )

    theoretical = apply_signal_policy(
        combined,
        policy,
    )

    segment = theoretical.iloc[
        len(history):
    ].copy()

    actual = minimum_holding_signals(
        segment["confirmed_signal"],
        min_holding_period=policy.min_holding_period,
        initial_position=state.position,
        initial_holding_age=state.holding_age,
    )

    segment["position"] = actual.to_numpy()

    next_state = PortfolioState(
        position=int(
            actual.attrs["final_position"]
        ),
        holding_age=int(
            actual.attrs["final_holding_age"]
        ),
    )

    return segment, next_state
