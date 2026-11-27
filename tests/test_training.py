import numpy as np
import pandas as pd
import torch

from atr_quant_ml.validation import (
    holdout_split,
    purged_walk_forward,
)
from atr_quant_ml.validation.metrics import (
    classification_metrics,
)
from atr_quant_ml.training import LSTMTrainer
from atr_quant_ml.models.persistence import (
    save_model,
    load_model,
)


def sample_dates():

    dates = pd.bdate_range(
        "2020-01-01", periods=600
    )

    ends = pd.Series(
        dates, index=dates
    ).shift(-21)

    return dates[:-21], ends


def test_walk_forward_no_leakage():

    dates, ends = sample_dates()

    folds = list(
        purged_walk_forward(dates, ends, 5)
    )

    assert len(folds) == 5

    for train, val in folds:

        assert train[-1] < val[0]

        assert (
            ends.reindex(dates).iloc[train].max()
            < dates[val[0]]
        )


def test_holdout_no_leakage():

    dates, ends = sample_dates()

    train, test = holdout_split(
        dates, ends, 0.10
    )

    assert (
        ends.reindex(dates).iloc[train].max()
        < dates[test[0]]
    )


def test_perfect_classification():

    metrics = classification_metrics(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )

    assert metrics["accuracy"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_constant_probability():

    metrics = classification_metrics(
        [0, 0, 1, 1],
        [0.6, 0.6, 0.6, 0.6],
    )

    assert metrics["roc_auc"] == 0.5
    assert metrics["balanced_accuracy"] == 0.5


def test_training_and_persistence(tmp_path):

    torch.set_num_threads(2)

    rng = np.random.default_rng(42)

    x_train = rng.normal(size=(100, 4))
    y_train = (x_train[:, 0] > 0).astype(int)

    x_val = rng.normal(size=(40, 4))
    y_val = (x_val[:, 0] > 0).astype(int)

    trainer = LSTMTrainer(
        input_size=4,
        hidden_size=8,
        num_layers=1,
        sequence_length=10,
        epochs=2,
        batch_size=16,
    )

    trainer.fit(
        x_train,
        y_train,
        x_val,
        y_val,
        verbose=False,
    )

    np.testing.assert_allclose(
        trainer.scaler.mean_,
        x_train.mean(axis=0),
    )

    p1 = trainer.predict_proba(x_val)

    assert len(p1) == 31
    assert np.isfinite(p1).all()

    save_model(trainer, tmp_path)

    restored, _ = load_model(tmp_path)

    p2 = restored.predict_proba(x_val)

    np.testing.assert_allclose(
        p1, p2, atol=1e-7
    )
