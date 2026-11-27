import numpy as np
import pandas as pd
import pytest
import torch

from atr_quant_ml.data.targets import build_targets
from atr_quant_ml.features import build_features
from atr_quant_ml.models import LSTMPredictor
from atr_quant_ml.models.logistic import build_logistic_model
from atr_quant_ml.signals import generate_signal
from atr_quant_ml.training.dataset import SequenceDataset


@pytest.fixture
def market_data():
    rng = np.random.default_rng(42)

    n = 1000

    index = pd.bdate_range(
        "2020-01-01",
        periods=n,
    )

    close = 100 * np.exp(
        np.cumsum(rng.normal(0.0003, 0.01, n))
    )

    return pd.DataFrame({
        "Close": close,
        "Volume": rng.integers(100000, 1000000, n),
    }, index=index)


def test_feature_count(market_data):
    features = build_features(market_data)
    assert features.shape == (600, 69)


def test_features_are_finite(market_data):
    features = build_features(market_data)
    assert np.isfinite(features.to_numpy()).all()


def test_no_feature_lookahead(market_data):
    full = build_features(market_data)
    partial = build_features(market_data.iloc[:800])

    pd.testing.assert_frame_equal(
        full.loc[partial.index],
        partial,
    )


def test_target_horizon(market_data):
    targets = build_targets(market_data, horizon=21)

    expected = (
        market_data["Close"].iloc[21]
        / market_data["Close"].iloc[0]
        - 1
    )

    assert targets["forward_return"].iloc[0] == pytest.approx(
        expected
    )


def test_target_tail(market_data):
    targets = build_targets(market_data, horizon=21)

    assert targets["target"].tail(21).isna().all()
    assert targets["label_end"].tail(21).isna().all()


def test_lstm_shape():
    model = LSTMPredictor()

    x = torch.randn(8, 60, 69)

    assert model(x).shape == (8, 1)


def test_lstm_probabilities():
    model = LSTMPredictor()

    probabilities = model.predict_proba(
        torch.randn(8, 60, 69)
    )

    assert torch.all(probabilities >= 0)
    assert torch.all(probabilities <= 1)


def test_lstm_backward():
    model = LSTMPredictor()

    x = torch.randn(4, 60, 69)
    y = torch.ones(4, 1)

    loss = torch.nn.BCEWithLogitsLoss()(model(x), y)
    loss.backward()

    assert torch.isfinite(loss)
    assert model.output.weight.grad is not None


def test_logistic_benchmark():
    rng = np.random.default_rng(42)

    x = rng.normal(size=(100, 69))
    y = (x[:, 0] > 0).astype(int)

    model = build_logistic_model()
    model.fit(x, y)

    assert model.predict_proba(x).shape == (100, 2)


def test_sequence_dataset():
    x = np.zeros((100, 69))
    y = np.ones(100)

    dataset = SequenceDataset(x, y, 60)

    assert len(dataset) == 41

    features, target = dataset[0]

    assert features.shape == (60, 69)
    assert target.shape == (1,)


@pytest.mark.parametrize(
    "probability,expected",
    [
        (0.70, "LONG"),
        (0.50, "NEUTRAL"),
        (0.30, "SHORT"),
        (0.60, "LONG"),
        (0.40, "SHORT"),
    ],
)
def test_signals(probability, expected):
    assert generate_signal(probability) == expected


def test_invalid_probability():
    with pytest.raises(ValueError):
        generate_signal(1.5)
