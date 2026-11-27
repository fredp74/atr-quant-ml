"""Portfolio market exposure analytics."""

import numpy as np
import pandas as pd


def market_exposure(positions: pd.Series) -> float:
    """Average absolute market exposure."""
    values = positions.astype(float)

    if values.empty:
        raise ValueError("Empty position series")

    if not np.isfinite(values).all():
        raise ValueError("Invalid positions")

    return float(values.abs().mean())


def net_exposure(positions: pd.Series) -> float:
    """Average signed market exposure."""
    market_exposure(positions)
    return float(positions.mean())


def exposure_statistics(
    positions: pd.Series,
) -> dict[str, float]:
    """Summarize portfolio positioning."""
    gross = market_exposure(positions)

    return {
        "market_exposure": gross,
        "net_exposure": net_exposure(positions),
        "long_ratio": float((positions > 0).mean()),
        "short_ratio": float((positions < 0).mean()),
        "neutral_ratio": float((positions == 0).mean()),
        "turnover": float(
            positions.diff().abs().sum()
            + abs(positions.iloc[0])
        ),
    }
