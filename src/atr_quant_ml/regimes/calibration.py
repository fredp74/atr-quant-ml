"""Probability calibration diagnostics.

ATR Quant ML
BUILD 012 - EXP005
AlgoTradingResearch.com
"""

import numpy as np
import pandas as pd


CALIBRATION_MODELS = (
    "historical",
    "logistic",
    "lstm",
)


def _validate_inputs(targets, probabilities):
    """Validate binary targets and probability vectors."""

    y = np.asarray(targets, dtype=float)
    p = np.asarray(probabilities, dtype=float)

    if y.ndim != 1 or p.ndim != 1:
        raise ValueError("Inputs must be one-dimensional")

    if len(y) != len(p):
        raise ValueError("Input lengths must match")

    if not np.isfinite(y).all():
        raise ValueError("Targets must be finite")

    if not np.isfinite(p).all():
        raise ValueError("Probabilities must be finite")

    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("Targets must be binary")

    if ((p < 0.0) | (p > 1.0)).any():
        raise ValueError("Probabilities must be in [0, 1]")

    return y, p


def _validate_bins(n_bins):
    if (
        isinstance(n_bins, bool)
        or not isinstance(n_bins, (int, np.integer))
        or n_bins < 2
    ):
        raise ValueError("n_bins must be an integer >= 2")


def _validate_epsilon(epsilon):
    if (
        isinstance(epsilon, bool)
        or not np.isfinite(epsilon)
        or not 0.0 < epsilon < 0.5
        or 1.0 - epsilon == 1.0
    ):
        raise ValueError("Invalid log loss epsilon")


def reliability_table(
    targets,
    probabilities,
    n_bins=10,
):
    """Return fixed-width probability calibration bins.

    Intervals are left-closed and right-open,
    except the final interval, which includes 1.
    Empty bins are retained.
    """

    _validate_bins(n_bins)

    y, p = _validate_inputs(
        targets,
        probabilities,
    )

    edges = (
        np.arange(n_bins + 1, dtype=float)
        / n_bins
    )

    assignments = np.searchsorted(
        edges,
        p,
        side="right",
    ) - 1

    assignments = np.clip(
        assignments,
        0,
        n_bins - 1,
    )

    rows = []

    for i in range(n_bins):
        mask = assignments == i
        count = int(mask.sum())

        mean_probability = (
            float(p[mask].mean())
            if count else np.nan
        )

        observed_frequency = (
            float(y[mask].mean())
            if count else np.nan
        )

        gap = (
            mean_probability - observed_frequency
            if count else np.nan
        )

        rows.append({
            "bin": i,
            "lower_bound": float(edges[i]),
            "upper_bound": float(edges[i + 1]),
            "observations": count,
            "positives": int(y[mask].sum()),
            "weight": count / len(y) if len(y) else 0.0,
            "mean_probability": mean_probability,
            "observed_frequency": observed_frequency,
            "calibration_gap": gap,
            "absolute_gap": abs(gap),
        })

    return pd.DataFrame(rows)


def calibration_metrics(
    targets,
    probabilities,
    reference_probabilities=None,
    n_bins=10,
    epsilon=1e-15,
):
    """Compute descriptive probability quality metrics."""

    _validate_bins(n_bins)
    _validate_epsilon(epsilon)

    y, p = _validate_inputs(
        targets,
        probabilities,
    )

    reference = None

    if reference_probabilities is not None:
        _, reference = _validate_inputs(
            y,
            reference_probabilities,
        )

    bins = reliability_table(
        y,
        p,
        n_bins=n_bins,
    )

    occupied = bins.loc[
        bins["observations"].gt(0)
    ]

    result = {
        "observations": len(y),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "positive_rate": np.nan,
        "mean_probability": np.nan,
        "probability_std": np.nan,
        "minimum_probability": np.nan,
        "maximum_probability": np.nan,
        "calibration_bias": np.nan,
        "brier_score": np.nan,
        "reference_brier_score": np.nan,
        "brier_skill_score": np.nan,
        "log_loss": np.nan,
        "ece": np.nan,
        "mce": np.nan,
        "occupied_bins": len(occupied),
        "total_bins": n_bins,
        "both_classes_present": (
            len(np.unique(y)) == 2
        ),
    }

    if len(y) == 0:
        return result

    brier = float(
        np.mean((p - y) ** 2)
    )

    clipped = np.clip(
        p,
        epsilon,
        1.0 - epsilon,
    )

    log_loss = float(
        -np.mean(
            y * np.log(clipped)
            + (1.0 - y) * np.log1p(-clipped)
        )
    )

    result.update({
        "positive_rate": float(y.mean()),
        "mean_probability": float(p.mean()),
        "probability_std": float(p.std(ddof=0)),
        "minimum_probability": float(p.min()),
        "maximum_probability": float(p.max()),
        "calibration_bias": float(p.mean() - y.mean()),
        "brier_score": brier,
        "log_loss": log_loss,
        "ece": float(
            (
                occupied["weight"]
                * occupied["absolute_gap"]
            ).sum()
        ),
        "mce": float(
            occupied["absolute_gap"].max()
        ),
    })

    if reference is not None:
        reference_brier = float(
            np.mean((reference - y) ** 2)
        )

        result["reference_brier_score"] = (
            reference_brier
        )

        if reference_brier > 0.0:
            result["brier_skill_score"] = (
                1.0 - brier / reference_brier
            )

    return result


def evaluate_calibration_models(
    frame,
    models=CALIBRATION_MODELS,
    reference_model="historical",
    n_bins=10,
    epsilon=1e-15,
):
    """Evaluate frozen models on identical observations."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a DataFrame")

    models = tuple(models)

    if not models or len(set(models)) != len(models):
        raise ValueError("Models must be nonempty and unique")

    required = {
        "target",
        reference_model,
        *models,
    }

    missing = required.difference(frame.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    rows = []

    for model in models:
        metrics = calibration_metrics(
            frame["target"],
            frame[model],
            reference_probabilities=frame[reference_model],
            n_bins=n_bins,
            epsilon=epsilon,
        )

        rows.append({
            "model": model,
            **metrics,
        })

    return pd.DataFrame(rows)


def evaluate_calibration_by_regime(
    frame,
    dimension,
    states,
    models=CALIBRATION_MODELS,
    reference_model="historical",
    n_bins=10,
    epsilon=1e-15,
    minimum_observations=100,
):
    """Evaluate calibration across predefined regimes."""

    if dimension not in frame.columns:
        raise ValueError("Missing regime dimension")

    states = tuple(states)

    if not states or len(set(states)) != len(states):
        raise ValueError("States must be nonempty and unique")

    if (
        isinstance(minimum_observations, bool)
        or not isinstance(
            minimum_observations,
            (int, np.integer),
        )
        or minimum_observations < 1
    ):
        raise ValueError("Invalid minimum observations")

    labels = frame[dimension]

    if labels.isna().any():
        raise ValueError("Missing regime labels")

    if not labels.isin(states).all():
        raise ValueError("Unknown regime labels")

    tables = []

    for state in states:
        subset = frame.loc[
            labels.eq(state)
        ]

        metrics = evaluate_calibration_models(
            subset,
            models=models,
            reference_model=reference_model,
            n_bins=n_bins,
            epsilon=epsilon,
        )

        metrics.insert(0, "regime", state)
        metrics.insert(0, "dimension", dimension)

        metrics["observed"] = len(subset) > 0

        metrics["minimum_sample_met"] = (
            len(subset) >= minimum_observations
        )

        metrics["eligible_for_comparison"] = (
            metrics["minimum_sample_met"]
            & metrics["both_classes_present"]
        )

        tables.append(metrics)

    return pd.concat(
        tables,
        ignore_index=True,
    )
