"""Forward-looking prediction targets."""

import numpy as np
import pandas as pd


def build_targets(
    df: pd.DataFrame,
    horizon: int = 21,
) -> pd.DataFrame:
    """Generate forward returns and directional labels."""

    if horizon < 1:
        raise ValueError("Horizon must be positive")

    df = df.sort_index()

    close = df["Close"]

    if (close <= 0).any():
        raise ValueError("Close prices must be positive")

    forward_return = close.shift(-horizon) / close - 1

    target = pd.Series(
        np.nan,
        index=df.index,
        dtype=float,
    )

    valid = forward_return.notna()

    target.loc[valid] = (
        forward_return.loc[valid] > 0
    ).astype(float)

    label_end = pd.Series(
        df.index,
        index=df.index,
    ).shift(-horizon)

    return pd.DataFrame({
        "forward_return": forward_return,
        "target": target,
        "label_end": label_end,
    })
