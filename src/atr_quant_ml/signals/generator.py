"""Probabilistic directional signal generation."""

import math


def generate_signal(
    probability_up: float,
    long_threshold: float = 0.60,
    short_threshold: float = 0.40,
) -> str:
    """Convert a model probability into a directional signal."""

    if not math.isfinite(probability_up):
        raise ValueError("Invalid probability")

    if not 0 <= probability_up <= 1:
        raise ValueError("Probability must be between 0 and 1")

    if not 0 <= short_threshold < long_threshold <= 1:
        raise ValueError("Invalid signal thresholds")

    if probability_up >= long_threshold:
        return "LONG"

    if probability_up <= short_threshold:
        return "SHORT"

    return "NEUTRAL"
