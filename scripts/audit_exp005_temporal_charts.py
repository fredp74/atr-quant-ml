"""Numerical integrity audit of EXP005 temporal charts.

ATR Quant ML - BUILD 012 K.8.3.
AlgoTradingResearch.
"""

import hashlib

from pathlib import Path

import numpy as np

from PIL import Image

from sklearn.metrics import roc_auc_score

from exp005_dashboard_data import (
    load_dashboard_inputs,
    verify_dashboard_inputs,
)

from plot_exp005_temporal_summary import (
    CHARTS,
    temporal_tables,
)


def close(actual, expected, tolerance=1e-10):

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0,
        atol=tolerance,
        equal_nan=True,
    )


def snapshot(directory):

    return {
        path.name: hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(directory.glob("*.png"))
    }


def main():

    print("ATR QUANT ML | BUILD 012 K.8.3")
    print("TEMPORAL AND EXECUTIVE INTEGRITY AUDIT")

    data = load_dashboard_inputs()

    verify_dashboard_inputs(data)

    research = data.research
    market = research.market

    directory = Path(
        data.configuration["artifacts"][
            "dashboard_directory"
        ]
    )

    before = snapshot(directory)

    assert len(before) == 24

    assert [
        int(name.split("_", 1)[0])
        for name in sorted(before)
    ] == list(range(1, 25))

    tables = temporal_tables(data)

    folds = np.asarray(research.folds)

    returns = np.asarray(
        research.returns,
        dtype=float,
    )

    positions = np.asarray(
        research.positions,
        dtype=float,
    )

    assert len(market) == 6824
    assert returns.shape == (6824, 9)
    assert positions.shape == (6824, 9)

    assert np.isfinite(returns).all()
    assert (returns > -1).all()
    assert np.isfinite(positions).all()

    predictive = tables["predictive"].set_index(
        ["fold", "model"],
        verify_integrity=True,
    )

    calibration = tables["calibration"].set_index(
        ["fold", "model"],
        verify_integrity=True,
    )

    economics = tables["economics"].set_index(
        ["fold", "strategy"],
        verify_integrity=True,
    )

    regimes = tables["regimes"].set_index(
        ["fold", "dimension", "regime"],
        verify_integrity=True,
    )

    predictive_models = (
        "majority",
        "historical",
        "logistic",
        "lstm",
    )

    calibration_models = (
        "historical",
        "logistic",
        "lstm",
    )

    assert len(predictive) == 16
    assert len(calibration) == 12
    assert len(economics) == 36
    assert len(regimes) == 36

    print("\n===== INDEPENDENT FOLD RECONSTRUCTION =====")

    for fold in (2, 3, 4, 5):

        mask = folds == fold
        subset = market.loc[mask]

        assert len(subset) == 1706

        target = subset["target"].to_numpy(
            dtype=float
        )

        assert set(target) == {0, 1}

        for model in predictive_models:

            probability = subset[model].to_numpy(
                dtype=float
            )

            assert np.isfinite(probability).all()

            assert (
                (probability >= 0)
                & (probability <= 1)
            ).all()

            auc = roc_auc_score(
                target,
                probability,
            )

            close(
                predictive.loc[
                    (fold, model), "roc_auc"
                ],
                auc,
            )

        for model in calibration_models:

            probability = subset[model].to_numpy(
                dtype=float
            )

            brier = np.mean(
                (probability - target) ** 2
            )

            close(
                calibration.loc[
                    (fold, model), "brier_score"
                ],
                brier,
            )

        for j, name in enumerate(
            research.strategy_names
        ):

            values = returns[mask, j]

            mean = values.mean()
            std = values.std(ddof=0)

            sharpe = (
                mean / std * np.sqrt(252)
                if std > 0
                else np.nan
            )

            row = economics.loc[(fold, name)]

            close(row["annualized_mean"], mean * 252)

            close(
                row["annualized_volatility"],
                std * np.sqrt(252),
            )

            close(row["sharpe"], sharpe)

            close(
                row["exposure"],
                positions[mask, j].mean(),
            )

            close(
                row["net_log_return"],
                np.log1p(values).sum(),
            )

        for dimension, states in {
            "trend_regime": (
                "bull", "sideways", "bear"
            ),
            "volatility_regime": (
                "low", "medium", "high"
            ),
            "drawdown_regime": (
                "normal", "correction", "stress"
            ),
        }.items():

            total = 0

            for state in states:

                count = int(
                    subset[dimension].eq(state).sum()
                )

                row = regimes.loc[
                    (fold, dimension, state)
                ]

                assert row["observations"] == count

                close(row["share"], count / 1706)

                total += count

            assert total == 1706

        print(
            f"Fold {fold}: "
            "ROC-AUC, Brier, economics, regimes PASS"
        )

    print("\n===== GLOBAL PREDICTIVE INTEGRITY =====")

    target = market["target"].to_numpy(dtype=float)

    probability = market["lstm"].to_numpy(dtype=float)

    historical = market["historical"].to_numpy(
        dtype=float
    )

    pooled_auc = roc_auc_score(target, probability)

    lstm_brier = np.mean(
        (probability - target) ** 2
    )

    historical_brier = np.mean(
        (historical - target) ** 2
    )

    brier_skill = 1 - lstm_brier / historical_brier

    weighted_auc = 0.0
    total_pairs = 0

    for fold in (2, 3, 4, 5):

        mask = folds == fold

        y = target[mask]
        p = probability[mask]

        positives = int(np.count_nonzero(y == 1))
        negatives = int(np.count_nonzero(y == 0))

        pairs = positives * negatives

        weighted_auc += roc_auc_score(y, p) * pairs
        total_pairs += pairs

    assert total_pairs > 0

    within_auc = weighted_auc / total_pairs

    close(pooled_auc, 0.535094, 1e-6)
    close(within_auc, 0.525701, 1e-6)
    close(lstm_brier, 0.231109, 1e-6)
    close(historical_brier, 0.229722, 1e-6)
    close(brier_skill, -0.006038, 1e-6)

    pooled_predictive = tables[
        "pooled_predictive"
    ].set_index("model")

    pooled_calibration = tables[
        "pooled_calibration"
    ].set_index("model")

    within = tables["within_auc"].set_index("model")

    close(
        pooled_predictive.loc["lstm", "roc_auc"],
        pooled_auc,
    )

    close(
        within.loc["lstm", "pair_weighted_fold_auc"],
        within_auc,
    )

    close(
        pooled_calibration.loc["lstm", "brier_score"],
        lstm_brier,
    )

    close(
        pooled_calibration.loc[
            "historical", "brier_score"
        ],
        historical_brier,
    )

    close(
        pooled_calibration.loc[
            "lstm", "brier_skill_score"
        ],
        brier_skill,
    )

    print("Pooled ROC-AUC:", pooled_auc)
    print("Within-fold ROC-AUC:", within_auc)
    print("LSTM Brier:", lstm_brier)
    print("Historical Brier:", historical_brier)
    print("Brier skill:", brier_skill)

    print("\n===== GLOBAL ECONOMIC INTEGRITY =====")

    global_table = tables["global_economic"]

    for j, name in enumerate(
        research.strategy_names
    ):

        values = returns[:, j]

        std = values.std(ddof=0)

        sharpe = (
            values.mean() / std * np.sqrt(252)
            if std > 0
            else np.nan
        )

        close(
            global_table.loc[
                name, "conditional_sharpe"
            ],
            sharpe,
        )

        close(
            global_table.loc[name, "net_log_return"],
            np.log1p(values).sum(),
        )

        close(
            economics.xs(
                name, level="strategy"
            )["net_log_return"].sum(),
            np.log1p(values).sum(),
        )

        print(name, "Sharpe:", sharpe, "PASS")

    print("\n===== EXECUTIVE STATISTICAL INTEGRITY =====")

    statistical = data.statistical_tables

    primary = statistical["primary_hypothesis_tests"]
    tests = statistical["hypothesis_tests"]
    summary = statistical["configuration_summary"]

    assert len(primary) == 528
    assert len(tests) == 3168
    assert len(summary) == 6

    assert len(research.regime_labels) == 22

    assert data.metadata["bootstrap_trajectories"] == 300000

    assert primary["conclusion"].value_counts().to_dict() == {
        "inconclusive": 415,
        "not_testable": 113,
    }

    assert tests["conclusion"].value_counts().to_dict() == {
        "inconclusive": 2461,
        "not_testable": 707,
    }

    assert summary["rejected"].sum() == 0

    print("Primary hypotheses: 528")
    print("Statistical evaluations: 3168")
    print("Bootstrap trajectories: 300000")
    print("Holm-adjusted rejections: 0")

    print("\n===== FOCUS TEMPORAL INTEGRITY =====")

    focus = market["composite_regime"].eq(
        "bear|medium|stress"
    ).to_numpy(dtype=bool)

    j = list(research.strategy_names).index("exp004")

    counts = []
    invested = []
    log_returns = []

    for fold in (2, 3, 4, 5):

        mask = focus & (folds == fold)

        counts.append(int(mask.sum()))

        invested.append(
            int(np.count_nonzero(
                positions[mask, j] > 0
            ))
        )

        log_returns.append(
            np.log1p(returns[mask, j]).sum()
        )

    assert counts == [46, 138, 40, 0]
    assert invested == [0, 0, 31, 0]

    close(
        log_returns,
        [0, 0, 0.085993, 0],
        1e-6,
    )

    archive = statistical["fold_contributions"]

    archive = archive.loc[
        archive["dimension"].eq("composite_regime")
        & archive["regime"].eq("bear|medium|stress")
        & archive["strategy"].eq("exp004")
    ].sort_values("fold")

    assert archive["observations"].tolist() == counts
    assert archive["invested_days"].tolist() == invested

    close(archive["net_log_return"], log_returns)

    print("Focus observations:", sum(counts))
    print("Focus invested days:", sum(invested))
    print("Focus fold log returns:", log_returns)

    print("\n===== PNG INTEGRITY =====")

    for path in sorted(directory.glob("*.png")):

        with Image.open(path) as image:

            assert image.format == "PNG"

            dpi = image.info.get("dpi")

            assert dpi is not None

            assert all(
                abs(value - 300) < 0.1
                for value in dpi
            )

            if path.name in CHARTS:

                assert image.size == (5400, 3600)

            print(
                path.name,
                image.size,
                "PASS",
            )

            image.verify()

    assert snapshot(directory) == before

    verify_dashboard_inputs(data)

    print("\n===== FINAL VALIDATION =====")
    print("Predictive fold evaluations: 16 PASS")
    print("Calibration fold evaluations: 12 PASS")
    print("Economic fold evaluations: 36 PASS")
    print("Regime composition evaluations: 36 PASS")
    print("Pooled ROC-AUC reconstruction: PASS")
    print("Within-fold ROC-AUC reconstruction: PASS")
    print("Brier skill reconstruction: PASS")
    print("Global economic integrity: PASS")
    print("Executive statistical integrity: PASS")
    print("Focus temporal integrity: PASS")
    print("PNG integrity: PASS")
    print("New chart dimensions: PASS")
    print("DPI verification: PASS")
    print("All 24 chart hashes unchanged: PASS")
    print("Frozen input integrity: PASS")
    print("Dashboard charts: 24 / 24")
    print("STATUS: BUILD 012 K.8.3 TEMPORAL INTEGRITY PASSED")


if __name__ == "__main__":

    main()
