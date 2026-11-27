"""Independent economic dashboard integrity audit.

ATR Quant ML - BUILD 012 K.6.3.
AlgoTradingResearch.com.
"""

from pathlib import Path
import hashlib

import numpy as np
from PIL import Image

from exp005_dashboard_data import (
    load_dashboard_inputs,
    verify_dashboard_inputs,
)

from plot_exp005_economic_performance import (
    CHARTS,
    economic_tables,
)


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def close(actual, expected, tolerance=1e-10):

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0,
        atol=tolerance,
    )


def main():

    print("ATR QUANT ML | BUILD 012 K.6.3 | EXP005")
    print("ECONOMIC DASHBOARD INTEGRITY AUDIT")

    data = load_dashboard_inputs()
    research = data.research

    output = Path(
        data.configuration["artifacts"][
            "dashboard_directory"
        ]
    )

    verify_dashboard_inputs(data)

    paths = sorted(output.glob("*.png"))

    assert len(paths) == 19

    assert [
        int(path.name.split("_", 1)[0])
        for path in paths
    ] == list(range(1, 20))

    hashes = {
        path.name: digest(path)
        for path in paths
    }

    print("\n===== PNG INTEGRITY =====")

    dimensions = (
        (4800, 3000),
        (4800, 3000),
        (4800, 3300),
        (4800, 3300),
    )

    for path in paths:

        with Image.open(path) as image:

            assert image.format == "PNG"

            close(
                image.info["dpi"],
                (300, 300),
                tolerance=0.1,
            )

            if path.name in CHARTS:

                index = CHARTS.index(path.name)

                assert image.size == dimensions[index]

                print(
                    path.name,
                    image.size,
                    image.info["dpi"],
                )

            image.verify()

    print("PNG integrity: PASS")
    print("DPI verification: PASS")

    global_table, regimes, paired, eligible, relative = (
        economic_tables(data)
    )

    print("\n===== INDEPENDENT GLOBAL RECONSTRUCTION =====")

    indexed = global_table.set_index("strategy")

    returns = np.asarray(
        research.returns,
        dtype=float,
    )

    positions = np.asarray(
        research.positions,
        dtype=float,
    )

    assert returns.shape == (6824, 9)
    assert positions.shape == (6824, 9)

    assert np.isfinite(returns).all()
    assert np.isfinite(positions).all()
    assert (returns > -1).all()

    for j, strategy in enumerate(
        research.strategy_names
    ):

        values = returns[:, j]
        reference = indexed.loc[strategy]

        mean = values.mean() * 252

        volatility = (
            values.std(ddof=0) * np.sqrt(252)
        )

        sharpe = mean / volatility

        net_log = np.log1p(values).sum()

        close(
            mean,
            reference["conditional_annualized_mean"],
        )

        close(
            volatility,
            reference["conditional_annualized_volatility"],
        )

        close(
            sharpe,
            reference["conditional_sharpe"],
        )

        close(
            net_log,
            reference["net_log_return"],
        )

        close(
            positions[:, j].mean(),
            reference["market_exposure"],
        )

        print(
            f"{strategy:24s} "
            f"Sharpe={sharpe:.8f} "
            f"NetLog={net_log:.8f} PASS"
        )

    print("Global economic reconstruction: PASS")

    print("\n===== REGIME RISK ATTRIBUTION =====")

    for dimension in (
        "trend_regime",
        "volatility_regime",
        "drawdown_regime",
        "composite_regime",
    ):

        for strategy in research.strategy_names:

            subset = regimes.loc[
                regimes["dimension"].eq(dimension)
                & regimes["strategy"].eq(strategy)
            ]

            assert subset["observations"].sum() == 6824

            close(
                subset["observation_weight"].sum(),
                1.0,
            )

            close(
                subset["variance_share"].sum(),
                1.0,
            )

            close(
                subset["net_log_return"].sum(),
                indexed.loc[
                    strategy, "net_log_return"
                ],
            )

            close(
                subset["log_cost_drag"].sum(),
                indexed.loc[
                    strategy, "log_cost_drag"
                ],
            )

        print(dimension, "PASS")

    print("Regime attribution: PASS")

    print("\n===== PAIRED ECONOMIC ATTRIBUTION =====")

    for benchmark in research.strategy_names:

        if benchmark == "exp004":
            continue

        active = indexed.loc["exp004"]
        reference = indexed.loc[benchmark]

        for dimension in (
            "trend_regime",
            "volatility_regime",
            "drawdown_regime",
            "composite_regime",
        ):

            subset = paired.loc[
                paired["benchmark"].eq(benchmark)
                & paired["dimension"].eq(dimension)
            ]

            close(
                subset["net_log_return_delta"].sum(),
                active["net_log_return"]
                - reference["net_log_return"],
            )

            close(
                subset["gross_log_return_delta"].sum(),
                active["gross_log_return"]
                - reference["gross_log_return"],
            )

            close(
                subset["log_cost_saving"].sum(),
                reference["log_cost_drag"]
                - active["log_cost_drag"],
            )

    print("Paired economic attribution: PASS")

    print("\n===== STATISTICAL ARCHIVE PARITY =====")

    primary = data.statistical_tables[
        "primary_hypothesis_tests"
    ]

    assert len(primary) == 528

    comparisons = relative.set_index(
        ["dimension", "regime", "benchmark"]
    )

    assert len(comparisons) == 176

    checked = 0

    for row in primary.itertuples(index=False):

        key = (
            row.dimension,
            row.regime,
            row.benchmark,
        )

        reference = comparisons.loc[key]

        if row.metric == "conditional_sharpe_delta":

            expected = reference[
                "conditional_sharpe_delta"
            ]

        elif row.metric == "annualized_mean_return_delta":

            expected = (
                reference["mean_daily_return_delta"]
                * 252
            )

        elif row.metric == "mean_daily_log_return_delta":

            expected = (
                reference["net_log_return_delta"]
                / reference["observations"]
            )

        else:

            raise ValueError(row.metric)

        close(
            row.observed,
            expected,
        )

        checked += 1

    assert checked == 528

    print("Primary observed statistics checked:", checked)
    print("Statistical archive parity: PASS")

    print("\n===== FOCUS REGIME TEMPORAL CONCENTRATION =====")

    focus = research.market[
        "composite_regime"
    ].eq(
        "bear|medium|stress"
    ).to_numpy(dtype=bool)

    folds = np.asarray(research.folds)

    active_index = tuple(
        research.strategy_names
    ).index("exp004")

    active_returns = returns[:, active_index]
    active_positions = positions[:, active_index]

    assert focus.sum() == 224

    expected_counts = {
        2: 46,
        3: 138,
        4: 40,
        5: 0,
    }

    expected_invested = {
        2: 0,
        3: 0,
        4: 31,
        5: 0,
    }

    for fold in (2, 3, 4, 5):

        mask = focus & (folds == fold)

        count = int(mask.sum())

        invested = int(
            (active_positions[mask] > 0).sum()
        )

        log_return = float(
            np.log1p(active_returns[mask]).sum()
        )

        assert count == expected_counts[fold]
        assert invested == expected_invested[fold]

        if fold != 4:

            close(log_return, 0.0)

        print(
            f"Fold {fold}: "
            f"observations={count} "
            f"invested={invested} "
            f"net_log={log_return:.8f}"
        )

    close(
        np.log1p(active_returns[focus]).sum(),
        0.085993,
        tolerance=1e-6,
    )

    assert (
        active_positions[focus] > 0
    ).sum() == 31

    print("Focus temporal concentration: PASS")

    print("\n===== FINAL INTEGRITY =====")

    assert {
        path.name: digest(path)
        for path in output.glob("*.png")
    } == hashes

    verify_dashboard_inputs(data)

    print("Dashboard chart integrity: PASS")
    print("Frozen input integrity: PASS")

    print("\n===== FINAL VALIDATION =====")
    print("Historical observations: 6824")
    print("Economic strategies: 9")
    print("Eligible regimes: 22")
    print("Dashboard charts: 19")
    print("Economic PNG integrity: PASS")
    print("Economic DPI verification: PASS")
    print("Global economic reconstruction: PASS")
    print("Regime attribution: PASS")
    print("Paired economic attribution: PASS")
    print("Statistical archive parity: PASS")
    print("Focus temporal concentration: PASS")
    print("Frozen input integrity: PASS")
    print("Model retraining: NO")
    print("Strategy recalculation: NO")
    print("Portfolio optimization: NO")
    print("Bootstrap reexecution: NO")
    print("Final holdout used: NO")
    print("STATUS: BUILD 012 K.6.3 ECONOMIC INTEGRITY PASSED")


if __name__ == "__main__":

    main()
