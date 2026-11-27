"""Independent statistical dashboard integrity audit.

ATR Quant ML - BUILD 012 K.7.3.
No bootstrap reexecution.
"""

import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image

from exp005_dashboard_data import (
    load_dashboard_inputs,
    verify_dashboard_inputs,
)

from plot_exp005_statistical_robustness import (
    CHARTS,
    DIMENSIONS,
    statistical_tables,
)

OUTPUT = Path(
    "artifacts/market_regimes/EXP005/dashboard"
)

KEYS = [
    "dimension",
    "regime",
    "strategy",
    "benchmark",
    "metric",
]

FOCUS = "bear|medium|stress"


def close(actual, expected, atol=1e-10):

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0,
        atol=atol,
        equal_nan=True,
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def bool_array(series):

    return (
        series.astype("string")
        .str.lower()
        .eq("true")
        .fillna(False)
        .to_numpy(dtype=bool)
    )


def conditional_metrics(values):

    mean = np.mean(values, axis=0)
    volatility = np.std(values, axis=0, ddof=0)

    sharpe = np.full(
        mean.shape,
        np.nan,
        dtype=float,
    )

    np.divide(
        mean * np.sqrt(252),
        volatility,
        out=sharpe,
        where=volatility > 0,
    )

    return np.column_stack([
        mean * 252,
        sharpe,
        np.log1p(values).mean(axis=0),
    ])


def audit_holm(tests, summary):

    configurations = 0

    for (method, block), group in tests.groupby(
        ["method", "block_size"]
    ):

        assert len(group) == 528
        assert not group.duplicated(KEYS).any()

        testable = group["conclusion"].ne(
            "not_testable"
        ).to_numpy(dtype=bool)

        raw = group["p_value"].to_numpy(dtype=float)

        assert np.isfinite(raw[testable]).all()
        assert np.isnan(raw[~testable]).all()

        assert (
            (raw[testable] > 0)
            & (raw[testable] <= 1)
        ).all()

        # Independent Holm implementation.
        # Non-testable hypotheses retain their family slots.

        values = np.where(testable, raw, 1.0)

        order = np.argsort(
            values,
            kind="stable",
        )

        ranked = values[order]

        adjusted_sorted = np.minimum(
            1.0,
            np.maximum.accumulate(
                ranked * np.arange(528, 0, -1)
            ),
        )

        adjusted = np.empty(528, dtype=float)

        adjusted[order] = adjusted_sorted
        adjusted[~testable] = np.nan

        close(
            adjusted,
            group["p_value_holm"].to_numpy(
                dtype=float
            ),
        )

        assert not (
            adjusted[testable] <= 0.05
        ).any()

        row = summary.loc[
            summary["method"].eq(method)
            & summary["block_size"].eq(block)
        ]

        assert len(row) == 1

        row = row.iloc[0]

        assert int(row["testable"]) == int(
            testable.sum()
        )

        assert int(row["not_testable"]) == int(
            (~testable).sum()
        )

        assert int(row["rejected"]) == 0

        close(
            row["minimum_raw_p_value"],
            raw[testable].min(),
        )

        close(
            row["minimum_holm_p_value"],
            adjusted[testable].min(),
        )

        configurations += 1

        print(
            method,
            block,
            "Holm parity: PASS",
        )

    assert configurations == 6

    print("Independent Holm verification: PASS")


def audit_primary(primary, tests):

    reference = tests.loc[
        tests["method"].eq("stationary")
        & tests["block_size"].eq(63)
    ].sort_values(KEYS).reset_index(drop=True)

    actual = primary.sort_values(
        KEYS
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        actual,
        reference[actual.columns],
        check_dtype=False,
        check_exact=False,
        rtol=0,
        atol=1e-12,
    )

    testable = actual["conclusion"].eq(
        "inconclusive"
    ).to_numpy(dtype=bool)

    valid = actual[
        "valid_replications"
    ].to_numpy(dtype=int)

    invalid = actual[
        "invalid_replications"
    ].to_numpy(dtype=int)

    assert np.all(valid + invalid == 50000)
    assert np.all(invalid[testable] == 0)

    intervals = actual[
        ["ci_lower", "ci_upper"]
    ].to_numpy(dtype=float)

    assert np.isfinite(
        intervals[testable]
    ).all()

    assert np.isnan(
        intervals[~testable]
    ).all()

    assert np.all(
        intervals[testable, 0]
        <= intervals[testable, 1]
    )

    assert testable.sum() == 415
    assert (~testable).sum() == 113

    print("Primary archive parity: PASS")
    print("Confidence interval integrity: PASS")
    print("Replication accounting: PASS")


def audit_lofo(data, stability, contributions):

    research = data.research

    returns = np.asarray(
        research.returns,
        dtype=float,
    )

    positions = np.asarray(
        research.positions,
        dtype=float,
    )

    folds = np.asarray(research.folds)

    names = list(research.strategy_names)

    active = names.index("exp004")

    metric_indices = {
        "annualized_mean_return_delta": 0,
        "conditional_sharpe_delta": 1,
        "mean_daily_log_return_delta": 2,
    }

    assert returns.shape == (6824, 9)
    assert positions.shape == (6824, 9)

    assert np.isfinite(returns).all()
    assert (returns > -1).all()

    evaluations = 0
    contribution_rows = 0

    for (dimension, regime), group in stability.groupby(
        ["dimension", "regime"]
    ):

        mask = (
            research.market[dimension]
            .eq(regime)
            .to_numpy(dtype=bool)
        )

        pooled = conditional_metrics(
            returns[mask]
        )

        assert mask.sum() >= 100

        for fold in (2, 3, 4, 5):

            retained = mask & (folds != fold)
            excluded = mask & (folds == fold)

            calculated = conditional_metrics(
                returns[retained]
            )

            subset = group.loc[
                group["excluded_fold"].eq(fold)
            ]

            assert len(subset) == 24

            for row in subset.itertuples(index=False):

                benchmark = names.index(
                    row.benchmark
                )

                metric = metric_indices[row.metric]

                pooled_delta = (
                    pooled[active, metric]
                    - pooled[benchmark, metric]
                )

                delta = (
                    calculated[active, metric]
                    - calculated[benchmark, metric]
                )

                close(row.pooled_delta, pooled_delta)
                close(row.leave_one_fold_out_delta, delta)

                assert row.pooled_observations == mask.sum()
                assert row.retained_observations == retained.sum()
                assert row.excluded_observations == excluded.sum()

                defined = bool(
                    np.isfinite(pooled_delta)
                    and np.isfinite(delta)
                )

                assert (
                    str(row.statistics_defined).lower()
                    == str(defined).lower()
                )

                sufficient = retained.sum() >= 100

                assert (
                    str(row.minimum_sample_met).lower()
                    == str(sufficient).lower()
                )

                if defined:

                    preserved = (
                        np.sign(pooled_delta)
                        == np.sign(delta)
                    )

                    assert (
                        str(row.sign_preserved).lower()
                        == str(bool(preserved)).lower()
                    )

                evaluations += 1

            subset = contributions.loc[
                contributions["dimension"].eq(dimension)
                & contributions["regime"].eq(regime)
                & contributions["fold"].eq(fold)
            ]

            assert len(subset) == 9

            for row in subset.itertuples(index=False):

                strategy = names.index(row.strategy)

                expected_log = np.log1p(
                    returns[excluded, strategy]
                ).sum()

                invested = np.count_nonzero(
                    positions[excluded, strategy] > 0
                )

                assert row.observations == excluded.sum()
                assert row.invested_days == invested

                close(row.net_log_return, expected_log)

                contribution_rows += 1

    assert evaluations == 2112
    assert contribution_rows == 792

    assert bool_array(
        stability["statistics_defined"]
    ).sum() == 2071

    assert bool_array(
        stability["minimum_sample_met"]
    ).sum() == 1968

    assert bool_array(
        stability["sign_preserved"]
    ).sum() == 1734

    print("Independent LOFO reconstruction: PASS")
    print("Fold contribution reconstruction: PASS")
    print("LOFO evaluations:", evaluations)
    print("Fold contribution rows:", contribution_rows)


def audit_focus(primary, stability, contributions):

    focus = primary.loc[
        primary["dimension"].eq("composite_regime")
        & primary["regime"].eq(FOCUS)
    ]

    assert len(focus) == 24

    sharpe = focus.loc[
        focus["metric"].eq(
            "conditional_sharpe_delta"
        )
    ]

    assert len(sharpe) == 8

    assert sharpe["invalid_replications"].eq(
        1081
    ).all()

    assert sharpe["conclusion"].eq(
        "not_testable"
    ).all()

    assert sharpe[
        ["ci_lower", "ci_upper", "p_value", "p_value_holm"]
    ].isna().all().all()

    lofo = stability.loc[
        stability["dimension"].eq("composite_regime")
        & stability["regime"].eq(FOCUS)
        & stability["metric"].eq(
            "conditional_sharpe_delta"
        )
    ]

    assert len(lofo) == 32

    excluded_four = lofo.loc[
        lofo["excluded_fold"].eq(4)
    ]

    assert len(excluded_four) == 8

    assert excluded_four[
        "leave_one_fold_out_delta"
    ].isna().all()

    excluded_three = lofo.loc[
        lofo["excluded_fold"].eq(3)
    ]

    assert excluded_three[
        "retained_observations"
    ].eq(86).all()

    assert not bool_array(
        excluded_three["minimum_sample_met"]
    ).any()

    fold_data = contributions.loc[
        contributions["dimension"].eq("composite_regime")
        & contributions["regime"].eq(FOCUS)
        & contributions["strategy"].eq("exp004")
    ].sort_values("fold")

    assert fold_data["observations"].tolist() == [
        46, 138, 40, 0
    ]

    assert fold_data["invested_days"].tolist() == [
        0, 0, 31, 0
    ]

    close(
        fold_data["net_log_return"].to_numpy(
            dtype=float
        ),
        [0, 0, 0.085993, 0],
        atol=1e-6,
    )

    print("Focus inference integrity: PASS")
    print("Focus temporal concentration: PASS")


def audit_png():

    charts = sorted(OUTPUT.glob("*.png"))

    assert len(charts) == 22

    assert [
        int(path.name.split("_", 1)[0])
        for path in charts
    ] == list(range(1, 23))

    for path in charts:

        with Image.open(path) as image:

            assert image.format == "PNG"

            dpi = image.info.get("dpi")

            assert dpi is not None

            assert all(
                abs(value - 300) < 0.1
                for value in dpi
            )

            if path.name in CHARTS:

                expected = DIMENSIONS[
                    CHARTS.index(path.name)
                ]

                assert image.size == expected

            image.verify()

    print("Dashboard inventory: PASS")
    print("PNG integrity: PASS")
    print("New chart dimensions: PASS")
    print("DPI verification: PASS")


def main():

    print("ATR QUANT ML | BUILD 012 K.7.3")
    print("STATISTICAL INTEGRITY AUDIT")

    hashes = {
        path.name: sha256(path)
        for path in OUTPUT.glob("*.png")
    }

    data = load_dashboard_inputs()

    verify_dashboard_inputs(data)

    (
        primary,
        tests,
        summary,
        stability,
        contributions,
    ) = statistical_tables(data)

    audit_holm(tests, summary)

    audit_primary(primary, tests)

    audit_lofo(data, stability, contributions)

    audit_focus(primary, stability, contributions)

    audit_png()

    verify_dashboard_inputs(data)

    current = {
        path.name: sha256(path)
        for path in OUTPUT.glob("*.png")
    }

    assert current == hashes

    print()
    print("===== FINAL VALIDATION =====")
    print("Independent Holm verification: PASS")
    print("Primary archive parity: PASS")
    print("Confidence interval integrity: PASS")
    print("Replication accounting: PASS")
    print("LOFO reconstruction: PASS")
    print("Fold contribution reconstruction: PASS")
    print("Focus inference integrity: PASS")
    print("Focus temporal concentration: PASS")
    print("Dashboard inventory: PASS")
    print("PNG and DPI integrity: PASS")
    print("All 22 chart hashes unchanged: PASS")
    print("Frozen input integrity: PASS")
    print("Model retraining: NO")
    print("Strategy recalculation: NO")
    print("Bootstrap reexecution: NO")
    print("Portfolio optimization: NO")
    print("Final holdout used: NO")
    print("STATUS: BUILD 012 K.7.3 STATISTICAL INTEGRITY PASSED")


if __name__ == "__main__":

    main()
