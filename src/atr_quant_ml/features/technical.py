"""Multi-horizon technical feature engineering."""

import numpy as np
import pandas as pd


STANFORD_WINDOWS = (1, 2, 3) + tuple(
    4 * k for k in range(1, 21)
)


def build_features(
    df: pd.DataFrame,
    windows: tuple[int, ...] = STANFORD_WINDOWS,
    sessions_per_week: int = 5,
) -> pd.DataFrame:
    """Generate momentum, volatility and volume features."""

    if sessions_per_week < 1:
        raise ValueError("sessions_per_week must be positive")

    df = df.sort_index()

    if not df.index.is_unique:
        raise ValueError("Duplicate timestamps")

    if (df["Close"] <= 0).any():
        raise ValueError("Close prices must be positive")

    log_returns = np.log(df["Close"]).diff()
    volume = df["Volume"]

    features = {}

    for weeks in windows:
        days = weeks * sessions_per_week

        if days < 2:
            raise ValueError("Feature window must be >= 2")

        features[f"momentum_{weeks}w"] = (
            log_returns.rolling(days).sum()
        )

        features[f"volatility_{weeks}w"] = (
            log_returns.rolling(days).std()
            * np.sqrt(days)
        )

        features[f"volume_{weeks}w"] = (
            volume.rolling(days).mean()
        )

    result = pd.DataFrame(features, index=df.index)

    return result.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
