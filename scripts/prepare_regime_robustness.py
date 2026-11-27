"""Frozen historical inputs for EXP005 statistical robustness.

ATR Quant ML - BUILD 012 J.6.1.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from analyze_regime_predictions import (
    DIMENSIONS,
    load_dataset,
)

from atr_quant_ml.regimes.protocol import (
    load_effective_protocol,
    verify_protocol_integrity,
)

from atr_quant_ml.regimes.economic_data import (
    load_frozen_economic_data,
    align_economic_data,
)

from atr_quant_ml.regimes.economic import (
    evaluate_economic_regimes,
)

from atr_quant_ml.regimes.bootstrap import (
    BOOTSTRAP_METRICS,
    RegimeBootstrapEngine,
)


@dataclass
class ResearchInputs:

    config: dict
    runtime: dict

    market: pd.DataFrame
    strategies: dict

    strategy_names: tuple
    regime_labels: tuple

    returns: np.ndarray
    positions: np.ndarray
    masks: np.ndarray
    folds: np.ndarray

    expected_deltas: np.ndarray

    engine: RegimeBootstrapEngine

    hypotheses: pd.DataFrame


def prepare_research_inputs():

    verify_protocol_integrity()

    config, runtime = load_effective_protocol()

    settings = config["statistical_robustness"]

    economic = config["economic"]

    assert settings["ddof"] == 0
    assert settings["risk_free_rate"] == 0
    assert settings["periods_per_year"] == 252

    assert not settings["model_retraining"]
    assert not settings["strategy_recalculation"]
    assert not settings["portfolio_optimization"]
    assert not settings["new_market_download"]
    assert not settings["final_holdout_used"]

    assert tuple(settings["metrics"]) == BOOTSTRAP_METRICS

    market = load_dataset(config)

    frozen = load_frozen_economic_data(
        economic
    )

    strategies = align_economic_data(
        market,
        frozen,
        tolerance=economic["numeric_tolerance"],
    )

    names = (
        settings["active_strategy"],
        *settings["benchmarks"],
    )

    assert len(names) == 9
    assert len(set(names)) == len(names)
    assert set(strategies) == set(names)

    assert len(market) == settings[
        "expected_observations"
    ]

    assert market.index.is_unique
    assert market.index.is_monotonic_increasing

    folds = market["fold"].to_numpy(
        dtype=np.int64
    )

    assert set(folds) == set(
        settings["validation_folds"]
    )

    for fold in settings["validation_folds"]:

        assert np.count_nonzero(
            folds == fold
        ) == 1706

    for name in names:

        assert strategies[name].index.equals(
            market.index
        )

    returns = np.column_stack([
        strategies[name]["net_return"].to_numpy(
            dtype=np.float64
        )
        for name in names
    ])

    positions = np.column_stack([
        strategies[name]["position"].to_numpy(
            dtype=np.float64
        )
        for name in names
    ])

    assert returns.shape == (6824, 9)
    assert positions.shape == returns.shape

    assert np.isfinite(returns).all()
    assert np.isfinite(positions).all()

    assert np.all(returns > -1)
    assert np.all(positions >= 0)
    assert np.all(positions <= 1)

    labels = []
    masks = []
    expected = []

    minimum = settings[
        "minimum_regime_observations"
    ]

    assert tuple(DIMENSIONS) == tuple(
        settings["dimensions"]
    )

    for dimension, states in DIMENSIONS.items():

        metrics = evaluate_economic_regimes(
            strategies,
            market[dimension],
            states,
            minimum_observations=minimum,
            models=names,
            periods_per_year=settings[
                "periods_per_year"
            ],
            risk_free_rate=settings[
                "risk_free_rate"
            ],
            ddof=settings["ddof"],
        )

        for state in states:

            mask = (
                market[dimension] == state
            ).to_numpy(dtype=bool)

            count = int(mask.sum())

            if count < minimum:
                continue

            labels.append((dimension, state))
            masks.append(mask)

            table = (
                metrics.loc[
                    metrics["regime"] == state
                ]
                .set_index("strategy")
                .loc[list(names)]
            )

            assert len(table) == len(names)

            assert (
                table["observations"] == count
            ).all()

            mean = table[
                "conditional_annualized_mean"
            ].to_numpy(dtype=float)

            sharpe = table[
                "conditional_sharpe"
            ].to_numpy(dtype=float)

            log_mean = (
                table["net_log_return"]
                .to_numpy(dtype=float)
                / count
            )

            expected.append(
                np.stack([
                    mean[0] - mean[1:],
                    sharpe[0] - sharpe[1:],
                    log_mean[0] - log_mean[1:],
                ], axis=-1)
            )

    labels = tuple(labels)

    masks = np.column_stack(masks)

    expected = np.asarray(
        expected,
        dtype=np.float64,
    )

    assert len(labels) == len(set(labels))

    assert len(labels) == settings[
        "expected_eligible_regimes"
    ]

    assert sum(
        dimension == "composite_regime"
        for dimension, _ in labels
    ) == settings[
        "expected_eligible_composite_regimes"
    ]

    assert masks.shape == (6824, 22)
    assert expected.shape == (22, 8, 3)

    engine = RegimeBootstrapEngine(
        returns,
        masks,
        active_index=0,
        periods_per_year=settings[
            "periods_per_year"
        ],
    )

    observed = engine.observed()

    np.testing.assert_array_equal(
        observed.observations[0],
        masks.sum(axis=0),
    )

    np.testing.assert_allclose(
        observed.deltas[0],
        expected,
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )

    rows = []

    for label, benchmark, metric in product(
        labels,
        names[1:],
        BOOTSTRAP_METRICS,
    ):

        dimension, regime = label

        rows.append({
            "dimension": dimension,
            "regime": regime,
            "strategy": names[0],
            "benchmark": benchmark,
            "metric": metric,
        })

    hypotheses = pd.DataFrame(rows)

    assert len(hypotheses) == settings[
        "expected_primary_hypotheses"
    ]

    assert not hypotheses.duplicated().any()

    verify_protocol_integrity()

    return ResearchInputs(
        config=config,
        runtime=runtime,
        market=market,
        strategies=strategies,
        strategy_names=names,
        regime_labels=labels,
        returns=returns,
        positions=positions,
        masks=masks,
        folds=folds,
        expected_deltas=expected,
        engine=engine,
        hypotheses=hypotheses,
    )


def main():

    data = prepare_research_inputs()

    settings = data.config[
        "statistical_robustness"
    ]

    print("===== FROZEN HISTORICAL DATASET =====")

    print("Observations:", len(data.market))
    print("Start:", data.market.index.min())
    print("End:", data.market.index.max())
    print("Strategies:", len(data.strategy_names))
    print("Eligible regimes:", len(data.regime_labels))

    print("\n===== ELIGIBLE REGIME UNIVERSE =====")

    for index, (dimension, regime) in enumerate(
        data.regime_labels
    ):

        print(
            f"{dimension:22s}",
            f"{regime:28s}",
            f"observations={data.masks[:, index].sum():4d}",
        )

    print("\n===== HYPOTHESIS UNIVERSE =====")

    print(
        data.hypotheses.groupby(
            ["dimension", "metric"],
            sort=False,
        ).size().to_string()
    )

    print("\n===== RESEARCH CONFIGURATION =====")

    print("Primary hypotheses:", len(data.hypotheses))
    print("Replications:", settings["replications"])
    print("Trajectories:", settings["expected_bootstrap_trajectories"])
    print("Evaluations:", settings["expected_total_evaluations"])

    print("Frozen economic consistency: PASS")
    print("Observed bootstrap consistency: PASS")
    print("Hypothesis universe integrity: PASS")
    print("Protocol integrity: PASS")

    print("Historical bootstrap executed: NO")
    print("Formal statistical inference: NO")
    print("Final holdout accessed: NO")

    print("STATUS: BUILD 012 J.6.1 HISTORICAL INPUTS PASSED")


if __name__ == "__main__":
    main()
