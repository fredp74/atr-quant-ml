"""Conditional predictive performance analytics.

ATR Quant ML
BUILD 012 - EXP005
AlgoTradingResearch.com
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    matthews_corrcoef,
)

from atr_quant_ml.regimes.predictive_data import MODELS


def _validate_threshold(threshold):
    if not np.isfinite(threshold):
        raise ValueError("Non-finite threshold")

    if not 0 < threshold < 1:
        raise ValueError("Threshold must be inside (0, 1)")


def _validate_inputs(target, probability):
    if not isinstance(target, pd.Series):
        raise TypeError("Target must be a Series")

    if not isinstance(probability, pd.Series):
        raise TypeError("Probability must be a Series")

    if len(target) == 0:
        raise ValueError("Empty predictive sample")

    if not target.index.equals(probability.index):
        raise ValueError("Index mismatch")

    if not target.index.is_unique:
        raise ValueError("Duplicate observations")

    if target.isna().any():
        raise ValueError("Missing target")

    if probability.isna().any():
        raise ValueError("Missing probability")

    if not target.isin([0, 1]).all():
        raise ValueError("Non-binary target")

    y = target.to_numpy(dtype=np.int64)
    p = probability.to_numpy(dtype=float)

    if not np.isfinite(p).all():
        raise ValueError("Non-finite probabilities")

    if ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities outside [0, 1]")

    return y, p


def _safe_divide(numerator, denominator):
    if denominator == 0:
        return np.nan

    return float(numerator / denominator)


def classification_metrics(
    target,
    probability,
    threshold=0.50,
):
    """Evaluate frozen binary predictions.

    Undefined metrics are returned as NaN.

    MCC follows the sklearn convention for constant
    predictions when both target classes are present.
    """

    _validate_threshold(threshold)

    y, p = _validate_inputs(
        target,
        probability,
    )

    predicted = (p >= threshold).astype(np.int64)

    n = len(y)

    tp = int(((y == 1) & (predicted == 1)).sum())
    tn = int(((y == 0) & (predicted == 0)).sum())
    fp = int(((y == 0) & (predicted == 1)).sum())
    fn = int(((y == 1) & (predicted == 0)).sum())

    positives = tp + fn
    negatives = tn + fp

    positive_rate = positives / n

    accuracy = (tp + tn) / n

    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    specificity = _safe_divide(tn, tn + fp)

    f1 = _safe_divide(
        2 * tp,
        2 * tp + fp + fn,
    )

    both_classes = positives > 0 and negatives > 0

    if both_classes:
        balanced_accuracy = (
            recall + specificity
        ) / 2

        auc = float(roc_auc_score(y, p))

        mcc = float(
            matthews_corrcoef(y, predicted)
        )
    else:
        balanced_accuracy = np.nan
        auc = np.nan
        mcc = np.nan

    return {
        "observations": n,
        "positives": positives,
        "negatives": negatives,
        "positive_rate": positive_rate,
        "predicted_positive_rate": float(
            predicted.mean()
        ),
        "mean_probability": float(p.mean()),
        "accuracy": float(accuracy),
        "balanced_accuracy": balanced_accuracy,
        "roc_auc": auc,
        "mcc": mcc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "always_up_accuracy": positive_rate,
        "observed_majority_accuracy": max(
            positive_rate,
            1 - positive_rate,
        ),
        "accuracy_edge_vs_always_up": (
            accuracy - positive_rate
        ),
        "auc_edge_vs_random": auc - 0.50,
        "both_classes_present": both_classes,
        "classification_threshold": float(threshold),
    }


def evaluate_models(
    frame,
    models=MODELS,
    threshold=0.50,
):
    """Evaluate all requested models on identical rows."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected DataFrame")

    models = tuple(models)

    if not models:
        raise ValueError("No models specified")

    if len(set(models)) != len(models):
        raise ValueError("Duplicate models")

    required = {"target", *models}

    if not required.issubset(frame.columns):
        raise ValueError("Missing predictive columns")

    rows = []

    for model in models:
        metrics = classification_metrics(
            frame["target"],
            frame[model],
            threshold=threshold,
        )

        rows.append({
            "model": model,
            **metrics,
        })

    return pd.DataFrame(rows)


def evaluate_by_regime(
    frame,
    regime_column,
    states,
    models=MODELS,
    threshold=0.50,
    minimum_observations=100,
):
    """Evaluate models by regime without dropping rare states."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected DataFrame")

    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("Expected DatetimeIndex")

    if (
        frame.index.hasnans
        or not frame.index.is_unique
        or not frame.index.is_monotonic_increasing
    ):
        raise ValueError("Invalid chronological index")

    if frame.empty:
        raise ValueError("Empty predictive sample")

    if regime_column not in frame.columns:
        raise ValueError("Missing regime column")

    if (
        isinstance(minimum_observations, bool)
        or not isinstance(
            minimum_observations,
            (int, np.integer),
        )
        or minimum_observations < 1
    ):
        raise ValueError("Invalid minimum observations")

    states = tuple(states)
    models = tuple(models)

    if not states or len(set(states)) != len(states):
        raise ValueError("Invalid regime states")

    regimes = frame[regime_column]

    if regimes.isna().any():
        raise ValueError("Missing regimes")

    if not regimes.isin(states).all():
        raise ValueError("Unexpected regime")

    # Validate all predictions before grouping.
    template = evaluate_models(
        frame,
        models=models,
        threshold=threshold,
    )

    # Episode starts must be identified on the full
    # chronology, never on a filtered regime subset.
    starts = (
        regimes.ne(regimes.shift())
        .fillna(True)
        .astype(bool)
    )

    rows = []

    for state in states:
        mask = regimes.eq(state)
        subset = frame.loc[mask]

        n = len(subset)

        episodes = int(
            (starts & mask).sum()
        )

        if n == 0:
            metrics = template.copy()

            for column in metrics.columns:
                if column not in (
                    "model",
                    "classification_threshold",
                ):
                    metrics[column] = np.nan

            count_columns = [
                "observations",
                "positives",
                "negatives",
                "true_positive",
                "true_negative",
                "false_positive",
                "false_negative",
            ]

            for column in count_columns:
                metrics[column] = 0

            metrics["both_classes_present"] = False

        else:
            metrics = evaluate_models(
                subset,
                models=models,
                threshold=threshold,
            )

        metrics.insert(0, "regime", state)
        metrics.insert(0, "dimension", regime_column)

        metrics["episodes"] = episodes

        metrics["minimum_sample_met"] = (
            n >= minimum_observations
        )

        metrics["observed"] = n > 0

        metrics["eligible_for_comparison"] = (
            metrics["minimum_sample_met"]
            & metrics["both_classes_present"]
        )

        rows.append(metrics)

    return pd.concat(
        rows,
        ignore_index=True,
    )


def evaluate_by_fold(
    frame,
    models=MODELS,
    threshold=0.50,
    fold_column="prediction_fold",
):
    """Evaluate predictions separately within each fold."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected DataFrame")

    if frame.empty:
        raise ValueError("Empty predictive sample")

    if fold_column not in frame.columns:
        raise ValueError("Missing fold column")

    if frame[fold_column].isna().any():
        raise ValueError("Missing fold labels")

    rows = []

    for fold, subset in frame.groupby(
        fold_column,
        sort=True,
        observed=True,
    ):
        metrics = evaluate_models(
            subset,
            models=models,
            threshold=threshold,
        )

        metrics.insert(0, "fold", fold)

        rows.append(metrics)

    return pd.concat(
        rows,
        ignore_index=True,
    )
