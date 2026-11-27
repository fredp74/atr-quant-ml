"""Regime-conditioned paired statistical inference.

ATR Quant ML - BUILD 012 - EXP005.
"""

import numpy as np
import pandas as pd

from atr_quant_ml.risk.robustness import (
    summarize_distribution,
)

from atr_quant_ml.regimes.bootstrap import (
    BOOTSTRAP_METRICS,
)

from atr_quant_ml.regimes.simulation import (
    RegimeBootstrapDistribution,
)


def summarize_regime_distribution(
    distribution,
    regime_labels,
    benchmarks,
    active_strategy="exp004",
    confidence_level=0.95,
):

    """Summarize every planned paired hypothesis."""

    if not isinstance(
        distribution,
        RegimeBootstrapDistribution,
    ):
        raise TypeError("Invalid bootstrap distribution")

    if (
        not np.isfinite(confidence_level)
        or not 0 < confidence_level < 1
    ):
        raise ValueError("Invalid confidence level")

    labels = tuple(
        tuple(label)
        for label in regime_labels
    )

    benchmarks = tuple(benchmarks)

    if not labels:
        raise ValueError("No regime labels")

    if any(
        len(label) != 2
        or any(
            not isinstance(value, str)
            or not value.strip()
            for value in label
        )
        for label in labels
    ):
        raise ValueError("Invalid regime label")

    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate regime labels")

    if not benchmarks:
        raise ValueError("No benchmarks")

    if any(
        not isinstance(name, str)
        or not name.strip()
        for name in benchmarks
    ):
        raise ValueError("Invalid benchmark name")

    if len(set(benchmarks)) != len(benchmarks):
        raise ValueError("Duplicate benchmarks")

    if (
        not isinstance(active_strategy, str)
        or not active_strategy.strip()
    ):
        raise ValueError("Invalid active strategy")

    if active_strategy in benchmarks:
        raise ValueError("Active strategy in benchmarks")

    observed = np.asarray(
        distribution.observed,
        dtype=np.float64,
    )

    samples = np.asarray(
        distribution.samples,
        dtype=np.float64,
    )

    observed_counts = np.asarray(
        distribution.observed_counts
    )

    regime_counts = np.asarray(
        distribution.regime_counts
    )

    replications = distribution.replications

    expected_shape = (
        len(labels),
        len(benchmarks),
        len(BOOTSTRAP_METRICS),
    )

    if observed.shape != expected_shape:
        raise ValueError("Invalid observed shape")

    if samples.shape != (
        replications,
        *expected_shape,
    ):
        raise ValueError("Invalid distribution shape")

    if replications < 2:
        raise ValueError("Insufficient replications")

    if observed_counts.shape != (len(labels),):
        raise ValueError("Invalid observed counts")

    if regime_counts.shape != (
        replications,
        len(labels),
    ):
        raise ValueError("Invalid regime counts")

    for counts in (
        observed_counts,
        regime_counts,
    ):

        if not np.issubdtype(
            counts.dtype,
            np.integer,
        ):
            raise ValueError("Counts must be integers")

        if np.any(counts < 0):
            raise ValueError("Negative regime counts")

    if np.any(observed_counts == 0):
        raise ValueError("Historically absent regime")

    absent = regime_counts == 0

    if not np.isnan(samples[absent]).all():
        raise ValueError(
            "Absent regime must have undefined statistics"
        )

    rows = []

    for r, (dimension, regime) in enumerate(labels):

        counts = regime_counts[:, r]

        for b, benchmark in enumerate(benchmarks):

            for m, metric in enumerate(
                BOOTSTRAP_METRICS
            ):

                value = observed[r, b, m]

                values = samples[:, r, b, m]

                summary = summarize_distribution(
                    values,
                    value,
                    confidence_level=confidence_level,
                    test=True,
                )

                observed_defined = bool(
                    np.isfinite(value)
                )

                invalid = summary[
                    "invalid_replications"
                ]

                testable = (
                    observed_defined
                    and invalid == 0
                    and np.isfinite(
                        summary["p_value"]
                    )
                )

                if not observed_defined:

                    status = "undefined_observed"

                elif invalid > 0:

                    status = "invalid_replications"

                elif not testable:

                    status = "undefined_inference"

                else:

                    status = "testable"

                if testable:

                    excludes_zero = bool(
                        summary["ci_lower"] > 0
                        or summary["ci_upper"] < 0
                    )

                    if value > 0:

                        direction = "positive"

                    elif value < 0:

                        direction = "negative"

                    else:

                        direction = "zero"

                else:

                    excludes_zero = pd.NA

                    direction = (
                        "undefined"
                        if not observed_defined
                        else (
                            "positive"
                            if value > 0
                            else (
                                "negative"
                                if value < 0
                                else "zero"
                            )
                        )
                    )

                rows.append({
                    "method": distribution.method,
                    "block_size": distribution.block_size,
                    "seed": distribution.seed,
                    "dimension": dimension,
                    "regime": regime,
                    "strategy": active_strategy,
                    "benchmark": benchmark,
                    "metric": metric,

                    "observations": int(
                        observed_counts[r]
                    ),

                    "bootstrap_min_observations": int(
                        counts.min()
                    ),

                    "bootstrap_max_observations": int(
                        counts.max()
                    ),

                    "bootstrap_mean_observations": float(
                        counts.mean()
                    ),

                    "absent_regime_replications": int(
                        np.count_nonzero(counts == 0)
                    ),

                    "confidence_level": confidence_level,

                    **summary,

                    "observed_defined": observed_defined,
                    "testable": bool(testable),
                    "inference_status": status,
                    "observed_direction": direction,
                    "ci_excludes_zero": excludes_zero,
                })

    result = pd.DataFrame(rows)

    result["ci_excludes_zero"] = (
        result["ci_excludes_zero"]
        .astype("boolean")
    )

    keys = [
        "method",
        "block_size",
        "dimension",
        "regime",
        "strategy",
        "benchmark",
        "metric",
    ]

    if result.duplicated(keys).any():
        raise ValueError("Duplicate hypothesis keys")

    expected_rows = int(
        np.prod(expected_shape)
    )

    if len(result) != expected_rows:
        raise ValueError("Incomplete inference table")

    return result
