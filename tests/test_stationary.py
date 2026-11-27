"""Tests for relative-volume feature engineering."""

import numpy as np
import pandas as pd

from atr_quant_ml.features import (
    build_features,
    build_stationary_features,
)


def sample_market():
    rng = np.random.default_rng(42)
    n = 1000

    close = 100 * np.exp(
        np.cumsum(rng.normal(0.0003, 0.01, n))
    )

    return pd.DataFrame({
        "Open": close,
        "High": close * 1.01,
        "Low": close * 0.99,
        "Close": close,
        "Volume": rng.integers(
            100000, 1000000, n
        ).astype(float),
    }, index=pd.bdate_range(
        "2020-01-01", periods=n
    ))


def test_stationary_feature_count():
    features = build_stationary_features(
        sample_market()
    )

    assert features.shape[1] == 69
    assert len(features) > 0
    assert np.isfinite(features.to_numpy()).all()


def test_volume_scale_invariance():
    market = sample_market()

    original = build_stationary_features(market)

    market["Volume"] *= 1000

    scaled = build_stationary_features(market)

    np.testing.assert_allclose(
        original.to_numpy(),
        scaled.to_numpy(),
        atol=1e-10,
    )


def test_stationary_no_lookahead():
    market = sample_market()

    full = build_stationary_features(market)

    partial = build_stationary_features(
        market.iloc[:800]
    )

    pd.testing.assert_frame_equal(
        full.loc[partial.index],
        partial,
    )


def test_non_volume_features_unchanged():
    market = sample_market()

    original = build_features(market)
    stationary = build_stationary_features(market)

    columns = [
        c for c in original.columns
        if not c.startswith("volume_")
    ]

    pd.testing.assert_frame_equal(
        original.loc[stationary.index, columns],
        stationary[columns],
    )
