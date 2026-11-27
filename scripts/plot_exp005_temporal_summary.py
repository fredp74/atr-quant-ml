"""Temporal and executive research dashboard for EXP005.

ATR Quant ML - BUILD 012 K.8.
AlgoTradingResearch.
"""

import hashlib

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from PIL import Image

from exp005_dashboard_data import (
    load_dashboard_inputs,
    verify_dashboard_inputs,
)

from exp005_dashboard_style import (
    new_figure,
    save_chart,
)

import matplotlib.pyplot as plt

from matplotlib.ticker import PercentFormatter

from analyze_regime_predictions import (
    MODELS,
    evaluate_models,
    evaluate_by_fold,
    within_fold_auc,
    validate_metrics,
)

from atr_quant_ml.regimes.calibration import (
    evaluate_calibration_models,
)

from plot_exp005_economic_performance import (
    economic_tables,
)


CHARTS = (
    "23_temporal_performance_stability.png",
    "24_executive_research_summary.png",
)

DIMENSIONS = (5400, 3600)

FOLDS = (2, 3, 4, 5)

STRATEGIES = {
    "exp004": "EXP004",
    "exp003_baseline": "EXP003",
    "buy_and_hold": "Buy & Hold",
    "walk_forward_ex_ante": "Walk-forward ex ante",
}

MODEL_LABELS = {
    "majority": "Majority",
    "historical": "Historical",
    "logistic": "Logistic",
    "lstm": "LSTM",
}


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


def temporal_tables(data):

    research = data.research
    market = research.market
    config = research.config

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

    close(
        market["prediction_fold"].to_numpy(),
        folds,
        tolerance=0,
    )

    threshold = config["predictive"][
        "classification_threshold"
    ]

    assert threshold == 0.50

    predictive = evaluate_by_fold(
        market,
        models=MODELS,
        threshold=threshold,
    )

    pooled_predictive = evaluate_models(
        market,
        models=MODELS,
        threshold=threshold,
    )

    validate_metrics(predictive)
    validate_metrics(pooled_predictive)

    assert len(predictive) == 16
    assert len(pooled_predictive) == 4

    assert not predictive.duplicated(
        ["fold", "model"]
    ).any()

    assert predictive["observations"].eq(
        1706
    ).all()

    within = within_fold_auc(predictive)

    settings = config["calibration"]

    calibration_models = tuple(settings["models"])

    assert calibration_models == (
        "historical",
        "logistic",
        "lstm",
    )

    assert set(calibration_models).issubset(MODELS)

    def calibrate(frame):

        return evaluate_calibration_models(
            frame,
            models=calibration_models,
            reference_model=settings[
                "reference_model"
            ],
            n_bins=settings["n_bins"],
            epsilon=settings["log_loss_epsilon"],
        )

    pooled_calibration = calibrate(market)

    calibration_rows = []
    economic_rows = []
    regime_rows = []

    for fold in FOLDS:

        mask = folds == fold
        subset = market.loc[mask]

        assert len(subset) == 1706

        calibration = calibrate(subset)

        calibration.insert(0, "fold", fold)

        calibration_rows.append(calibration)

        for j, name in enumerate(
            research.strategy_names
        ):

            values = returns[mask, j]

            mean = values.mean()
            volatility = values.std(ddof=0)

            economic_rows.append({
                "fold": fold,
                "strategy": name,
                "observations": len(values),
                "annualized_mean": mean * 252,
                "annualized_volatility": (
                    volatility * np.sqrt(252)
                ),
                "sharpe": (
                    mean / volatility * np.sqrt(252)
                    if volatility > 0
                    else np.nan
                ),
                "exposure": positions[
                    mask, j
                ].mean(),
                "net_log_return": np.log1p(
                    values
                ).sum(),
            })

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

            for state in states:

                count = int(
                    subset[dimension].eq(
                        state
                    ).sum()
                )

                regime_rows.append({
                    "fold": fold,
                    "dimension": dimension,
                    "regime": state,
                    "observations": count,
                    "share": count / len(subset),
                })

    calibration = pd.concat(
        calibration_rows,
        ignore_index=True,
    )

    economics = pd.DataFrame(economic_rows)
    regimes = pd.DataFrame(regime_rows)

    assert len(calibration) == (
        len(FOLDS) * len(calibration_models)
    ) == 12

    assert len(pooled_calibration) == 3

    assert set(calibration["model"]) == set(
        calibration_models
    )

    assert set(pooled_calibration["model"]) == set(
        calibration_models
    )

    assert calibration["observations"].eq(
        1706
    ).all()

    assert pooled_calibration["observations"].eq(
        6824
    ).all()

    for fold in FOLDS:

        assert set(
            calibration.loc[
                calibration["fold"].eq(fold),
                "model",
            ]
        ) == set(calibration_models)
    assert len(economics) == 36
    assert len(regimes) == 36

    assert not calibration.duplicated(
        ["fold", "model"]
    ).any()

    close(
        regimes.groupby(
            ["fold", "dimension"]
        )["share"].sum().to_numpy(),
        1,
    )

    for model in calibration_models:

        subset = calibration.loc[
            calibration["model"].eq(model)
        ]

        pooled = pooled_calibration.loc[
            pooled_calibration["model"].eq(model)
        ].iloc[0]

        assert subset["observations"].sum() == 6824

        close(
            np.average(
                subset["brier_score"],
                weights=subset["observations"],
            ),
            pooled["brier_score"],
        )

        for fold in FOLDS:

            mask = folds == fold

            target = market.loc[
                mask, "target"
            ].to_numpy(dtype=float)

            probability = market.loc[
                mask, model
            ].to_numpy(dtype=float)

            expected_brier = np.mean(
                (probability - target) ** 2
            )

            actual = subset.loc[
                subset["fold"].eq(fold),
                "brier_score",
            ].iloc[0]

            close(actual, expected_brier)

    global_economic, conditional, _, _, _ = (
        economic_tables(data)
    )

    global_economic = global_economic.set_index(
        "strategy"
    )

    for j, name in enumerate(
        research.strategy_names
    ):

        subset = economics.loc[
            economics["strategy"].eq(name)
        ]

        close(
            subset["net_log_return"].sum(),
            np.log1p(returns[:, j]).sum(),
        )

        close(
            subset["exposure"].mean(),
            positions[:, j].mean(),
        )

        close(
            subset["net_log_return"].sum(),
            global_economic.loc[
                name, "net_log_return"
            ],
        )

    sharpe = economics.pivot(
        index="fold",
        columns="strategy",
        values="sharpe",
    )

    close(
        sharpe["exp004"],
        [0.337508, 0.447917, 0.587429, 0.820070],
        tolerance=1e-6,
    )

    close(
        sharpe["exp003_baseline"],
        [-0.260852, 0.278846, 0.636506, 0.875198],
        tolerance=1e-6,
    )

    lstm = pooled_predictive.set_index(
        "model"
    ).loc["lstm"]

    close(
        lstm["roc_auc"],
        0.535094,
        tolerance=1e-6,
    )

    close(
        within.set_index("model").loc[
            "lstm", "pair_weighted_fold_auc"
        ],
        0.525701,
        tolerance=1e-6,
    )

    close(
        pooled_calibration.set_index(
            "model"
        ).loc["lstm", "brier_skill_score"],
        -0.006038,
        tolerance=1e-6,
    )

    return {
        "predictive": predictive,
        "pooled_predictive": pooled_predictive,
        "within_auc": within,
        "calibration": calibration,
        "pooled_calibration": pooled_calibration,
        "economics": economics,
        "global_economic": global_economic,
        "conditional_economic": conditional,
        "regimes": regimes,
    }


def plot_temporal(tables, configuration):

    theme = configuration["theme"]

    fig = new_figure(
        "Temporal Performance and Regime Stability",
        (
            "Historical validation folds 2-5 | "
            "1,706 observations per fold | "
            "Descriptive comparisons"
        ),
        configuration,
        width=18,
        height=12,
    )

    axes = fig.subplots(2, 2)

    fig.subplots_adjust(
        left=0.09,
        right=0.96,
        bottom=0.14,
        top=0.83,
        hspace=0.46,
        wspace=0.27,
    )

    model_colors = {
        "lstm": theme["cyan"],
        "logistic": theme["orange"],
        "historical": theme["muted"],
        "majority": theme["green"],
    }

    ax = axes[0, 0]

    for model in (
        "lstm", "logistic", "historical"
    ):

        subset = tables["predictive"].loc[
            tables["predictive"]["model"].eq(model)
        ].sort_values("fold")

        ax.plot(
            subset["fold"],
            subset["roc_auc"],
            marker="o",
            linewidth=2,
            color=model_colors[model],
            label=MODEL_LABELS[model],
        )

    ax.axhline(
        0.50,
        color=theme["muted"],
        linestyle="--",
        linewidth=1,
    )

    ax.set_title(
        "A. Predictive discrimination",
        loc="left",
    )

    ax.set_ylabel("ROC-AUC")

    ax.legend(fontsize=9)

    ax = axes[0, 1]

    for model in (
        "lstm", "logistic", "historical"
    ):

        subset = tables["calibration"].loc[
            tables["calibration"]["model"].eq(model)
        ].sort_values("fold")

        ax.plot(
            subset["fold"],
            subset["brier_score"],
            marker="o",
            linewidth=2,
            color=model_colors[model],
            label=MODEL_LABELS[model],
        )

    ax.set_title(
        "B. Probability calibration",
        loc="left",
    )

    ax.set_ylabel(
        "Brier score (lower is better)"
    )

    ax.legend(fontsize=9)

    ax = axes[1, 0]

    strategy_colors = {
        "exp004": theme["cyan"],
        "exp003_baseline": theme["orange"],
        "buy_and_hold": theme["green"],
        "walk_forward_ex_ante": theme["muted"],
    }

    for strategy, label in STRATEGIES.items():

        subset = tables["economics"].loc[
            tables["economics"]["strategy"].eq(
                strategy
            )
        ].sort_values("fold")

        ax.plot(
            subset["fold"],
            subset["sharpe"],
            marker="o",
            linewidth=2,
            color=strategy_colors[strategy],
            label=label,
        )

    ax.axhline(
        0,
        color=theme["muted"],
        linestyle="--",
        linewidth=1,
    )

    ax.set_title(
        "C. Net economic performance",
        loc="left",
    )

    ax.set_ylabel("Annualized Sharpe ratio")

    ax.legend(
        fontsize=9,
        ncol=2,
        loc="lower right",
    )

    for ax in (
        axes[0, 0],
        axes[0, 1],
        axes[1, 0],
    ):

        ax.set_xticks(
            FOLDS,
            ["Fold 2", "Fold 3", "Fold 4", "Fold 5"],
        )

        ax.set_xlim(1.85, 5.15)

    ax = axes[1, 1]

    regime = tables["regimes"]

    x = np.arange(4)

    groups = (
        (
            "trend_regime",
            ("bull", "sideways", "bear"),
            -0.25,
        ),
        (
            "volatility_regime",
            ("low", "medium", "high"),
            0,
        ),
        (
            "drawdown_regime",
            ("normal", "correction", "stress"),
            0.25,
        ),
    )

    colors = (
        theme["green"],
        theme["orange"],
        theme["red"],
    )

    for dimension, states, offset in groups:

        bottom = np.zeros(4)

        for state, color in zip(states, colors):

            values = regime.loc[
                regime["dimension"].eq(dimension)
                & regime["regime"].eq(state)
            ].sort_values(
                "fold"
            )["share"].to_numpy()

            ax.bar(
                x + offset,
                values,
                bottom=bottom,
                width=0.21,
                color=color,
            )

            bottom += values

        close(bottom, 1)

    for i in x:

        for offset, label in (
            (-0.25, "T"),
            (0, "V"),
            (0.25, "D"),
        ):

            ax.text(
                i + offset,
                1.025,
                label,
                ha="center",
                fontsize=9,
                color=theme["muted"],
            )

    ax.set_title(
        "D. Market regime composition",
        loc="left",
    )

    ax.set_xticks(
        x,
        ["Fold 2", "Fold 3", "Fold 4", "Fold 5"],
    )

    ax.set_ylim(0, 1.10)

    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )

    ax.set_ylabel("Observation share")

    fig.text(
        0.07,
        0.093,
        (
            "T = Trend (bull / sideways / bear) | "
            "V = Volatility (low / medium / high) | "
            "D = Drawdown (normal / correction / stress)"
        ),
        fontsize=10,
        color=theme["muted"],
    )

    fig.text(
        0.07,
        0.067,
        (
            "Green / orange / red indicate the three "
            "ordered states in each dimension. "
            "Fold metrics are descriptive, not independent tests."
        ),
        fontsize=10,
        color=theme["orange"],
    )

    return fig


def plot_executive(data, tables):

    configuration = data.configuration
    theme = configuration["theme"]

    fig = new_figure(
        "EXP005 Executive Research Summary",
        (
            "BUILD 012 | Market Regime Analysis | "
            "Historical validation: 1995-2022"
        ),
        configuration,
        width=18,
        height=12,
    )

    primary = data.statistical_tables[
        "primary_hypothesis_tests"
    ]

    summary = data.statistical_tables[
        "configuration_summary"
    ]

    stability = data.statistical_tables[
        "leave_one_fold_out"
    ]

    assert len(primary) == 528
    assert len(stability) == 2112

    rejected = int(summary["rejected"].sum())

    assert rejected == 0

    kpis = (
        (
            f"{len(data.research.market):,}",
            "Historical observations",
        ),
        (
            str(len(data.research.regime_labels)),
            "Eligible market regimes",
        ),
        (
            f"{data.metadata['bootstrap_trajectories']:,}",
            "Bootstrap trajectories",
        ),
        (
            str(rejected),
            "Holm-adjusted rejections",
        ),
    )

    for i, (value, label) in enumerate(kpis):

        ax = fig.add_axes([
            0.07 + i * 0.225,
            0.745,
            0.21,
            0.115,
        ])

        ax.set_facecolor(theme["panel"])

        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.text(
            0.07,
            0.62,
            value,
            transform=ax.transAxes,
            fontsize=25,
            fontweight="bold",
            color=theme["cyan"],
        )

        ax.text(
            0.07,
            0.22,
            label,
            transform=ax.transAxes,
            fontsize=11,
            color=theme["muted"],
        )

    predictive = tables[
        "pooled_predictive"
    ].set_index("model")

    calibration = tables[
        "pooled_calibration"
    ].set_index("model")

    within = tables[
        "within_auc"
    ].set_index("model")

    global_economic = tables["global_economic"]

    ax = fig.add_axes([
        0.07, 0.415, 0.41, 0.27
    ])

    ax.axis("off")

    ax.set_title(
        "A. Predictive and calibration evidence",
        loc="left",
        pad=14,
    )

    lines = (
        (
            "Pooled LSTM ROC-AUC",
            f"{predictive.loc['lstm', 'roc_auc']:.6f}",
        ),
        (
            "Within-fold pair-weighted ROC-AUC",
            f"{within.loc['lstm', 'pair_weighted_fold_auc']:.6f}",
        ),
        (
            "LSTM Brier score",
            f"{calibration.loc['lstm', 'brier_score']:.6f}",
        ),
        (
            "Historical reference Brier score",
            f"{calibration.loc['historical', 'brier_score']:.6f}",
        ),
        (
            "LSTM Brier skill vs historical",
            f"{calibration.loc['lstm', 'brier_skill_score']:.2%}",
        ),
    )

    for i, (label, value) in enumerate(lines):

        y = 0.90 - i * 0.16

        ax.text(
            0.02, y, label,
            fontsize=12,
            color=theme["muted"],
        )

        ax.text(
            0.98, y, value,
            ha="right",
            fontsize=14,
            fontweight="bold",
            color=theme["cyan"],
        )

    ax.text(
        0.02,
        0.04,
        "Weak global discrimination; negative global Brier skill.",
        fontsize=10,
        color=theme["orange"],
    )

    ax = fig.add_axes([
        0.59, 0.445, 0.35, 0.235
    ])

    names = list(STRATEGIES)

    values = global_economic.loc[
        names, "conditional_sharpe"
    ].to_numpy(dtype=float)

    labels = [
        STRATEGIES[name] for name in names
    ]

    bars = ax.barh(
        labels,
        values,
        color=[
            theme["cyan"],
            theme["orange"],
            theme["green"],
            theme["muted"],
        ],
    )

    ax.invert_yaxis()

    ax.set_xlim(0, max(values) * 1.25)

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=5,
        fontsize=11,
    )

    ax.set_title(
        "B. Global net economic performance",
        loc="left",
        pad=14,
    )

    ax.set_xlabel("Annualized Sharpe ratio")

    ax = fig.add_axes([
        0.07, 0.16, 0.41, 0.20
    ])

    ax.axis("off")

    ax.set_title(
        "C. Statistical robustness",
        loc="left",
        pad=12,
    )

    counts = primary["conclusion"].value_counts()

    statistical_lines = (
        f"{len(primary):,} primary hypotheses",
        (
            f"{counts['inconclusive']:,} inconclusive | "
            f"{counts['not_testable']:,} not testable"
        ),
        (
            f"{data.metadata['statistical_evaluations']:,} "
            "evaluations across six configurations"
        ),
        "No Holm-adjusted rejection at alpha = 0.05",
        "No statistical equivalence established",
    )

    for i, line in enumerate(statistical_lines):

        ax.text(
            0.02,
            0.90 - i * 0.18,
            line,
            fontsize=12,
            color=(
                theme["orange"]
                if i >= 3
                else theme["white"]
            ),
        )

    ax = fig.add_axes([
        0.55, 0.16, 0.40, 0.20
    ])

    ax.axis("off")

    ax.set_title(
        "D. Temporal concentration and next steps",
        loc="left",
        pad=12,
    )

    focus = data.statistical_tables[
        "fold_contributions"
    ]

    focus = focus.loc[
        focus["dimension"].eq("composite_regime")
        & focus["regime"].eq("bear|medium|stress")
        & focus["strategy"].eq("exp004")
    ].sort_values("fold")

    assert focus["observations"].tolist() == [
        46, 138, 40, 0
    ]

    assert focus["invested_days"].tolist() == [
        0, 0, 31, 0
    ]

    close(
        focus["net_log_return"].to_numpy(),
        [0, 0, 0.085993, 0],
        tolerance=1e-6,
    )

    temporal_lines = (
        "Post-hoc focus: bear | medium | stress",
        (
            f"{focus['observations'].sum()} observations | "
            f"{focus['invested_days'].sum()} invested days"
        ),
        "All focus investment and net log gain in Fold 4",
        "BUILD 013: walk-forward portfolio allocation",
        "BUILD 014: independent final holdout validation",
    )

    for i, line in enumerate(temporal_lines):

        ax.text(
            0.02,
            0.90 - i * 0.18,
            line,
            fontsize=12,
            color=(
                theme["orange"]
                if i < 3
                else theme["white"]
            ),
        )

    fig.text(
        0.07,
        0.105,
        (
            "SCIENTIFIC CONCLUSION: "
            "Regime-dependent historical performance; "
            "no statistically established outperformance."
        ),
        fontsize=13,
        fontweight="bold",
        color=theme["orange"],
    )

    fig.text(
        0.07,
        0.075,
        (
            "Conditional results are exploratory. "
            "Model selection uncertainty is not captured "
            "by the archived bootstrap. "
            "Independent confirmation remains necessary."
        ),
        fontsize=10,
        color=theme["muted"],
    )

    return fig


def validate_png(path):

    with Image.open(path) as image:

        assert image.format == "PNG"

        assert image.size == DIMENSIONS, (
            path.name,
            image.size,
        )

        dpi = image.info.get("dpi")

        assert dpi is not None

        assert all(
            abs(value - 300) < 0.1
            for value in dpi
        )

        image.verify()


def main():

    print("ATR QUANT ML | BUILD 012 K.8.2")
    print("TEMPORAL AND EXECUTIVE CHART GENERATOR")

    data = load_dashboard_inputs()

    configuration = data.configuration

    output = Path(
        configuration["artifacts"][
            "dashboard_directory"
        ]
    )

    existing = sorted(output.glob("*.png"))

    assert len(existing) == 22

    assert [
        int(path.name.split("_", 1)[0])
        for path in existing
    ] == list(range(1, 23))

    previous_hashes = {
        path.name: digest(path)
        for path in existing
    }

    assert not any(
        (output / name).exists()
        for name in CHARTS
    )

    verify_dashboard_inputs(data)

    tables = temporal_tables(data)

    for name in (
        "predictive",
        "calibration",
        "economics",
        "regimes",
    ):

        print(f"\n===== {name.upper()} =====")

        print(
            tables[name].to_string(index=False)
        )

    published = []

    with TemporaryDirectory(
        prefix="exp005_temporal_",
        dir=output.parent,
    ) as temporary:

        staging = Path(temporary)

        generators = (
            lambda: plot_temporal(
                tables, configuration
            ),
            lambda: plot_executive(
                data, tables
            ),
        )

        for name, generator in zip(
            CHARTS, generators
        ):

            destination = save_chart(
                generator(),
                staging / name,
                configuration,
            )

            validate_png(destination)

            print(
                f"Generated: {name} | "
                "5400 x 3600 | 300 DPI"
            )

        verify_dashboard_inputs(data)

        assert {
            name: digest(output / name)
            for name in previous_hashes
        } == previous_hashes

        try:

            for name in CHARTS:

                destination = output / name

                if destination.exists():
                    raise FileExistsError(destination)

                (staging / name).rename(destination)

                published.append(destination)

            assert {
                path.name
                for path in output.glob("*.png")
            } == set(previous_hashes) | set(CHARTS)

            assert {
                name: digest(output / name)
                for name in previous_hashes
            } == previous_hashes

            for path in published:
                validate_png(path)

            verify_dashboard_inputs(data)

        except BaseException:

            for path in published:
                path.unlink(missing_ok=True)

            raise

    print("\n===== FINAL VALIDATION =====")
    print("Predictive fold evaluations: 16")
    print("Calibration fold evaluations: 12")
    print("Economic fold evaluations: 36")
    print("Regime composition evaluations: 36")
    print("Predictive metric parity: PASS")
    print("Brier score reconstruction: PASS")
    print("Economic reconstruction: PASS")
    print("Executive statistical integrity: PASS")
    print("Previous 22 chart hashes: PASS")
    print("New PNG integrity: PASS")
    print("Exact dimensions: PASS")
    print("DPI verification: PASS")
    print("Frozen input integrity: PASS")
    print("New charts generated: 2")
    print("Dashboard charts: 24 / 24")
    print("Model retraining: NO")
    print("Strategy recalculation: NO")
    print("Bootstrap reexecution: NO")
    print("Portfolio optimization: NO")
    print("Final holdout used: NO")
    print("STATUS: BUILD 012 K.8.2 TEMPORAL CHARTS GENERATED")


if __name__ == "__main__":

    main()
