"""Classification metrics for financial forecasting."""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true,
    probabilities,
    threshold: float = 0.5,
) -> dict:

    y = np.asarray(y_true).reshape(-1)
    p = np.asarray(probabilities).reshape(-1)

    if len(y) != len(p) or len(y) == 0:
        raise ValueError("Invalid prediction dimensions")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid binary targets")

    if not np.isfinite(p).all():
        raise ValueError("Non-finite probabilities")

    if ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probabilities")

    predicted = (p >= threshold).astype(int)

    auc = (
        float(roc_auc_score(y, p))
        if len(np.unique(y)) == 2
        else None
    )

    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, predicted)
        ),
        "precision": float(
            precision_score(y, predicted, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predicted, zero_division=0)
        ),
        "f1": float(
            f1_score(y, predicted, zero_division=0)
        ),
        "roc_auc": auc,
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "up_frequency": float(y.mean()),
        "observations": int(len(y)),
    }
