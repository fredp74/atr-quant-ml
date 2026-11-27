"""Descriptive leave-one-fold-out stability analysis.

ATR Quant ML - BUILD 012 - EXP005.
"""

import numpy as np
import pandas as pd

from atr_quant_ml.regimes.bootstrap import (
    BOOTSTRAP_METRICS,
)


def conditional_statistics(
    values,
    periods_per_year=252,
):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    if values.ndim != 2:
        raise ValueError("Expected 2D return matrix")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite returns")

    if np.any(values <= -1):
        raise ValueError("Invalid net returns")

    if (
        isinstance(periods_per_year, (bool, np.bool_))
        or not isinstance(
            periods_per_year,
            (int, np.integer),
        )
        or periods_per_year < 1
    ):
        raise ValueError("Invalid annualization")

    n, strategies = values.shape

    if n == 0:

        return np.full(
            (strategies, 3),
            np.nan,
        )

    mean = values.mean(axis=0)

    std = values.std(
        axis=0,
        ddof=0,
    )

    constant = np.all(
        values == values[0],
        axis=0,
    )

    std[constant] = 0

    sharpe = np.divide(
        mean * np.sqrt(periods_per_year),
        std,
        out=np.full_like(mean, np.nan),
        where=std > 0,
    )

    log_mean = np.log1p(
        values
    ).mean(axis=0)

    return np.column_stack([
        mean * periods_per_year,
        sharpe,
        log_mean,
    ])


def analyze_fold_stability(
    returns,
    positions,
    masks,
    folds,
    regime_labels,
    strategy_names,
    validation_folds=(2, 3, 4, 5),
    minimum_observations=100,
    periods_per_year=252,
):

    returns = np.asarray(
        returns,
        dtype=np.float64,
    )

    positions = np.asarray(
        positions,
        dtype=np.float64,
    )

    masks = np.asarray(masks)
    folds = np.asarray(folds)

    if returns.ndim != 2:
        raise ValueError("Invalid return matrix")

    if positions.shape != returns.shape:
        raise ValueError("Position shape mismatch")

    n, k = returns.shape

    if n < 1 or k < 2:
        raise ValueError("Insufficient input dimensions")

    if not np.isfinite(returns).all():
        raise ValueError("Non-finite returns")

    if np.any(returns <= -1):
        raise ValueError("Invalid returns")

    if not np.isfinite(positions).all():
        raise ValueError("Non-finite positions")

    if np.any(positions < 0) or np.any(positions > 1):
        raise ValueError("Invalid positions")

    if masks.shape != (n, len(regime_labels)):
        raise ValueError("Regime mask shape mismatch")

    if masks.dtype != np.bool_:
        raise ValueError("Expected boolean masks")

    if folds.shape != (n,):
        raise ValueError("Fold shape mismatch")

    if not np.issubdtype(folds.dtype, np.integer):
        raise ValueError("Invalid fold identifiers")

    if set(folds) != set(validation_folds):
        raise ValueError("Unexpected validation folds")

    if len(set(validation_folds)) != len(validation_folds):
        raise ValueError("Duplicate validation fold")

    if len(strategy_names) != k:
        raise ValueError("Strategy name mismatch")

    if len(set(strategy_names)) != k:
        raise ValueError("Duplicate strategy name")

    if len(set(regime_labels)) != len(regime_labels):
        raise ValueError("Duplicate regime label")

    if (
        isinstance(minimum_observations, (bool, np.bool_))
        or not isinstance(
            minimum_observations,
            (int, np.integer),
        )
        or minimum_observations < 1
    ):
        raise ValueError("Invalid observation threshold")

    if np.any(
        masks.sum(axis=0) < minimum_observations
    ):
        raise ValueError("Ineligible pooled regime")

    stability_rows = []
    contribution_rows = []

    for index, (dimension, regime) in enumerate(
        regime_labels
    ):

        mask = masks[:, index]

        pooled = conditional_statistics(
            returns[mask],
            periods_per_year,
        )

        pooled_delta = (
            pooled[0] - pooled[1:]
        )

        pooled_log = np.log1p(
            returns[mask]
        ).sum(axis=0)

        fold_log_sum = np.zeros(k)

        fold_observation_sum = 0

        for fold in validation_folds:

            included = mask & (folds == fold)

            retained = mask & (folds != fold)

            included_n = int(included.sum())
            retained_n = int(retained.sum())

            fold_observation_sum += included_n

            assert included_n + retained_n == int(
                mask.sum()
            )

            included_log = np.log1p(
                returns[included]
            ).sum(axis=0)

            fold_log_sum += included_log

            for strategy_index, strategy in enumerate(
                strategy_names
            ):

                exposure = (
                    float(
                        positions[
                            included,
                            strategy_index,
                        ].mean()
                    )
                    if included_n > 0
                    else np.nan
                )

                invested_days = int(
                    np.count_nonzero(
                        positions[
                            included,
                            strategy_index,
                        ] > 0
                    )
                )

                contribution_rows.append({
                    "dimension": dimension,
                    "regime": regime,
                    "fold": fold,
                    "strategy": strategy,
                    "observations": included_n,
                    "invested_days": invested_days,
                    "market_exposure": exposure,
                    "net_log_return": included_log[
                        strategy_index
                    ],
                    "pooled_net_log_return": pooled_log[
                        strategy_index
                    ],
                })

            reduced = conditional_statistics(
                returns[retained],
                periods_per_year,
            )

            reduced_delta = (
                reduced[0] - reduced[1:]
            )

            for benchmark_index, benchmark in enumerate(
                strategy_names[1:]
            ):

                for metric_index, metric in enumerate(
                    BOOTSTRAP_METRICS
                ):

                    original = pooled_delta[
                        benchmark_index,
                        metric_index,
                    ]

                    remaining = reduced_delta[
                        benchmark_index,
                        metric_index,
                    ]

                    defined = bool(
                        np.isfinite(original)
                        and np.isfinite(remaining)
                    )

                    stability_rows.append({
                        "dimension": dimension,
                        "regime": regime,
                        "excluded_fold": fold,
                        "strategy": strategy_names[0],
                        "benchmark": benchmark,
                        "metric": metric,
                        "pooled_observations": int(
                            mask.sum()
                        ),
                        "excluded_observations": included_n,
                        "retained_observations": retained_n,
                        "minimum_sample_met": (
                            retained_n >= minimum_observations
                        ),
                        "pooled_delta": original,
                        "leave_one_fold_out_delta": remaining,
                        "delta_change": (
                            remaining - original
                            if defined
                            else np.nan
                        ),
                        "statistics_defined": defined,
                        "sign_preserved": (
                            bool(
                                np.sign(original)
                                == np.sign(remaining)
                            )
                            if defined
                            else pd.NA
                        ),
                        "formal_inference": False,
                    })

        assert fold_observation_sum == int(
            mask.sum()
        )

        np.testing.assert_allclose(
            fold_log_sum,
            pooled_log,
            rtol=1e-10,
            atol=1e-12,
        )

    stability = pd.DataFrame(stability_rows)

    contributions = pd.DataFrame(
        contribution_rows
    )

    stability["sign_preserved"] = (
        stability["sign_preserved"]
        .astype("boolean")
    )

    expected_stability = (
        len(regime_labels)
        * len(validation_folds)
        * (k - 1)
        * len(BOOTSTRAP_METRICS)
    )

    expected_contributions = (
        len(regime_labels)
        * len(validation_folds)
        * k
    )

    assert len(stability) == expected_stability

    assert len(contributions) == expected_contributions

    assert not stability.duplicated([
        "dimension",
        "regime",
        "excluded_fold",
        "strategy",
        "benchmark",
        "metric",
    ]).any()

    assert not contributions.duplicated([
        "dimension",
        "regime",
        "fold",
        "strategy",
    ]).any()

    return stability, contributions
