"""Historical bootstrap integration preflight.

ATR Quant ML - BUILD 012 - EXP005.
"""

from pathlib import Path
from time import perf_counter
import hashlib

import numpy as np
import yaml

from threadpoolctl import threadpool_limits

from analyze_regime_predictions import (
    CONFIG,
    DIMENSIONS,
    load_dataset,
)

from atr_quant_ml.regimes.economic_data import (
    load_frozen_economic_data,
    align_economic_data,
)

from atr_quant_ml.regimes.economic import (
    evaluate_economic_regimes,
)

from atr_quant_ml.regimes.bootstrap import (
    RegimeBootstrapEngine,
)

from atr_quant_ml.regimes.simulation import (
    simulate_regime_bootstrap,
)

from atr_quant_ml.risk.bootstrap import (
    bootstrap_indices,
)


def verify_protocol():

    manifest = Path(
        "docs/protocols/EXP005_protocol.sha256"
    )

    for line in manifest.read_text(
        encoding="utf-8"
    ).splitlines():

        digest, filename = line.split(maxsplit=1)

        actual = hashlib.sha256(
            Path(filename.strip()).read_bytes()
        ).hexdigest()

        assert actual == digest, filename


def direct_statistics(sample, active_index=0):

    k = sample.shape[1]

    benchmarks = [
        i for i in range(k)
        if i != active_index
    ]

    if len(sample) == 0:

        return np.full(
            (k - 1, 3),
            np.nan,
        )

    mean = sample.mean(axis=0)

    std = sample.std(axis=0, ddof=0)

    constant = np.all(
        sample == sample[0],
        axis=0,
    )

    std[constant] = 0.0

    sharpe = np.divide(
        mean * np.sqrt(252),
        std,
        out=np.full(k, np.nan),
        where=std > 0,
    )

    log_mean = np.log1p(sample).mean(axis=0)

    return np.stack(
        [
            (
                mean[active_index]
                - mean[benchmarks]
            ) * 252,

            sharpe[active_index]
            - sharpe[benchmarks],

            log_mean[active_index]
            - log_mean[benchmarks],
        ],
        axis=-1,
    )


def main():

    verify_protocol()

    config = yaml.safe_load(
        CONFIG.read_text(encoding="utf-8")
    )

    settings = config["statistical_robustness"]
    economic = config["economic"]

    assert settings["ddof"] == 0
    assert settings["risk_free_rate"] == 0.0
    assert settings["periods_per_year"] == 252

    market = load_dataset(config)

    strategies = load_frozen_economic_data(
        economic
    )

    aligned = align_economic_data(
        market,
        strategies,
        tolerance=economic["numeric_tolerance"],
    )

    names = [
        settings["active_strategy"],
        *settings["benchmarks"],
    ]

    returns = np.column_stack([
        aligned[name]["net_return"].to_numpy(
            dtype=np.float64
        )
        for name in names
    ])

    minimum = settings[
        "minimum_regime_observations"
    ]

    masks = []
    labels = []
    expected = []

    for dimension, states in DIMENSIONS.items():

        metrics = evaluate_economic_regimes(
            aligned,
            market[dimension],
            states,
            minimum_observations=minimum,
            models=names,
            periods_per_year=252,
            risk_free_rate=0.0,
            ddof=0,
        )

        for state in states:

            mask = (
                market[dimension] == state
            ).to_numpy(dtype=bool)

            n = int(mask.sum())

            if n < minimum:
                continue

            masks.append(mask)

            labels.append(
                (dimension, state)
            )

            table = (
                metrics.loc[
                    metrics["regime"] == state
                ]
                .set_index("strategy")
                .loc[names]
            )

            mean = table[
                "conditional_annualized_mean"
            ].to_numpy()

            sharpe = table[
                "conditional_sharpe"
            ].to_numpy()

            log_mean = (
                table["net_log_return"].to_numpy()
                / n
            )

            expected.append(
                np.stack(
                    [
                        mean[0] - mean[1:],
                        sharpe[0] - sharpe[1:],
                        log_mean[0] - log_mean[1:],
                    ],
                    axis=-1,
                )
            )

    masks = np.column_stack(masks)

    expected = np.asarray(expected)

    assert returns.shape == (6824, 9)
    assert masks.shape == (6824, 22)
    assert expected.shape == (22, 8, 3)

    assert sum(
        dimension == "composite_regime"
        for dimension, _ in labels
    ) == 13

    engine = RegimeBootstrapEngine(
        returns,
        masks,
        active_index=0,
        periods_per_year=252,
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

    print("Historical alignment: PASS")
    print("Module I metric reproduction: PASS")

    print("\n===== ELIGIBLE REGIMES =====")

    for label, count in zip(
        labels,
        masks.sum(axis=0),
    ):

        print(
            f"{label[0]:22s} "
            f"{label[1]:30s} "
            f"{count:5d}"
        )

    maximum_error = 0.0

    print("\n===== GENERATOR INTEGRATION =====")

    with threadpool_limits(
        limits=4,
        user_api="blas",
    ):

        for method in settings["methods"]:

            for block_size in settings["block_sizes"]:

                result = simulate_regime_bootstrap(
                    engine,
                    method=method,
                    block_size=block_size,
                    replications=32,
                    batch_size=16,
                    seed=42,
                )

                assert result.samples.shape == (
                    32, 22, 8, 3
                )

                rng = np.random.default_rng(42)

                for row in range(32):

                    indices = bootstrap_indices(
                        len(returns),
                        block_size,
                        rng,
                        method,
                    )

                    for regime in range(22):

                        selected = indices[
                            masks[indices, regime]
                        ]

                        direct = direct_statistics(
                            returns[selected]
                        )

                        actual = result.samples[
                            row, regime
                        ]

                        assert result.regime_counts[
                            row, regime
                        ] == len(selected)

                        np.testing.assert_allclose(
                            actual,
                            direct,
                            rtol=1e-10,
                            atol=1e-12,
                            equal_nan=True,
                        )

                        finite = np.isfinite(direct)

                        if finite.any():

                            maximum_error = max(
                                maximum_error,
                                float(np.max(
                                    np.abs(
                                        actual[finite]
                                        - direct[finite]
                                    )
                                )),
                            )

                print(
                    f"{method:12s} "
                    f"block={block_size:3d} "
                    f"seconds={result.elapsed_seconds:.6f} "
                    "PASS"
                )

    print("\n===== BATCH SIZE REPRODUCIBILITY =====")

    with threadpool_limits(
        limits=4,
        user_api="blas",
    ):

        first = simulate_regime_bootstrap(
            engine,
            replications=33,
            batch_size=7,
        )

        second = simulate_regime_bootstrap(
            engine,
            replications=33,
            batch_size=16,
        )

    np.testing.assert_array_equal(
        first.regime_counts,
        second.regime_counts,
    )

    np.testing.assert_allclose(
        first.samples,
        second.samples,
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )

    print("Batch size reproducibility: PASS")

    print("\n===== BLAS PERFORMANCE BENCHMARK =====")

    reference = None
    timings = []

    for threads in (1, 2, 4, 8, 16):

        measurements = []

        with threadpool_limits(
            limits=threads,
            user_api="blas",
        ):

            # Warm-up.
            simulate_regime_bootstrap(
                engine,
                replications=16,
                batch_size=16,
            )

            for _ in range(3):

                started = perf_counter()

                result = simulate_regime_bootstrap(
                    engine,
                    method="stationary",
                    block_size=63,
                    replications=256,
                    batch_size=128,
                    seed=42,
                )

                measurements.append(
                    perf_counter() - started
                )

                if reference is None:
                    reference = result

                np.testing.assert_array_equal(
                    result.regime_counts,
                    reference.regime_counts,
                )

                np.testing.assert_allclose(
                    result.samples,
                    reference.samples,
                    rtol=1e-10,
                    atol=1e-12,
                    equal_nan=True,
                )

        elapsed = float(
            np.median(measurements)
        )

        throughput = 256 / elapsed

        timings.append(
            (elapsed, threads)
        )

        print(
            f"Threads={threads:2d} "
            f"Median seconds={elapsed:.6f} "
            f"Replications/sec={throughput:.2f}"
        )

    best_seconds, best_threads = min(timings)

    estimate = (
        best_seconds / 256
    ) * 60000

    print("\n===== HISTORICAL PREFLIGHT SUMMARY =====")

    print("Historical observations:", len(returns))
    print("Strategies:", len(names))
    print("Eligible regimes:", len(labels))
    print("Eligible composite regimes: 13")
    print("Hypotheses per configuration:", expected.size)
    print("Generator configurations tested: 6")
    print("Maximum absolute numerical error:", maximum_error)
    print("Recommended BLAS threads:", best_threads)

    print(
        "Indicative full simulation minutes:",
        round(estimate / 60, 2),
    )

    print("Direct numerical comparison: PASS")
    print("Module I consistency: PASS")
    print("Batch reproducibility: PASS")
    print("BLAS numerical consistency: PASS")

    verify_protocol()

    print("Protocol integrity: PASS")
    print("Formal statistical inference: NO")
    print("Full historical simulation: NO")
    print("Strategy recalculation: NO")
    print("Model retraining: NO")
    print("Final holdout accessed: NO")
    print("Portfolio optimization: NO")

    print(
        "STATUS: BUILD 012 J.2 "
        "HISTORICAL PREFLIGHT PASSED"
    )


if __name__ == "__main__":
    main()
