"""Market data providers for ATR Quant ML."""

import numpy as np
import pandas as pd
import yfinance as yf


def download_ohlcv(
    symbol: str,
    start: str = "1980-01-01",
    end: str | None = None,
    interval: str = "1d",
) -> pd.DataFrame:
    """Download and validate historical OHLCV data."""

    df = yf.download(
        symbol,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    if df.empty:
        raise ValueError(f"No market data available for {symbol}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[required].copy()
    df = df.sort_index()
    df = df.loc[~df.index.duplicated(keep="last")]
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    df = df.loc[
        (df["Close"] > 0) & (df["Volume"] >= 0)
    ]

    if df.empty:
        raise ValueError("No valid OHLCV observations")

    return df
