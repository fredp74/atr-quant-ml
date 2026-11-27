"""ATR Quant ML - BUILD 012 - EXP005.

Descriptive predictive performance dashboard.
Frozen historical validation predictions only.
"""

import hashlib
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import PercentFormatter
from PIL import Image
from sklearn.metrics import roc_curve, auc

from exp005_dashboard_data import (
    load_dashboard_inputs,
    verify_dashboard_inputs,
)

from atr_quant_ml.regimes.predictive import (
    evaluate_models,
    evaluate_by_regime,
    evaluate_by_fold,
)


ROOT = Path(
    "artifacts/market_regimes/EXP005/dashboard"
)

MODELS = (
    "majority",
    "historical",
    "logistic",
    "lstm",
)

MODEL_LABELS = {
    "majority": "Majority",
    "historical": "Historical",
    "logistic": "Logistic",
    "lstm": "LSTM",
}

DIMENSIONS = {
    "trend_regime": (
        "bull", "sideways", "bear",
    ),
    "volatility_regime": (
        "low", "medium", "high",
    ),
    "drawdown_regime": (
        "normal", "correction", "stress",
    ),
}

DIMENSION_LABELS = {
    "trend_regime": "Trend",
    "volatility_regime": "Volatility",
    "drawdown_regime": "Drawdown",
    "composite_regime": "Composite",
}

METRICS = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced Accuracy",
    "f1": "F1 Score - Up class",
    "roc_auc": "ROC-AUC",
}

EXPECTED = {
    "09_predictive_performance_by_regime.png":
        (4800, 3000),
    "10_classification_performance_by_regime.png":
        (4800, 3000),
    "11_roc_curves_by_market_regime.png":
        (4800, 3600),
    "12_predictive_performance_by_fold.png":
        (4800, 2700),
}

DPI = 300


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def configure_theme(data):
    theme = data.configuration["theme"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "figure.facecolor": theme["navy"],
        "axes.facecolor": theme["panel"],
        "axes.edgecolor": theme["grid"],
        "axes.labelcolor": theme["white"],
        "axes.titlecolor": theme["white"],
        "text.color": theme["white"],
        "xtick.color": theme["muted"],
        "ytick.color": theme["muted"],
        "grid.color": theme["grid"],
        "grid.alpha": 0.55,
        "legend.facecolor": theme["panel"],
        "legend.edgecolor": theme["grid"],
        "legend.labelcolor": theme["white"],
        "savefig.facecolor": theme["navy"],
        "savefig.dpi": DPI,
    })

    return theme


def model_colors(theme):
    return {
        "majority": theme["muted"],
        "historical": theme["orange"],
        "logistic": theme["green"],
        "lstm": theme["cyan"],
    }


def decorate(fig, title, subtitle, data):
    theme = data.configuration["theme"]
    branding = data.configuration["branding"]

    fig.text(
        0.07, 0.965, title,
        fontsize=26,
        fontweight="bold",
        va="top",
    )

    fig.text(
        0.07, 0.918, subtitle,
        fontsize=12,
        color=theme["muted"],
        va="top",
    )

    fig.text(
        0.07, 0.035,
        branding["footer"],
        fontsize=8,
        color=theme["muted"],
    )

    fig.text(
        0.96, 0.035,
        branding["research_notice"],
        fontsize=8,
        color=theme["muted"],
        ha="right",
    )


def save_chart(fig, staging, name):
    path = staging / name

    fig.savefig(
        path,
        dpi=DPI,
        format="png",
        bbox_inches=None,
    )

    plt.close(fig)

    with Image.open(path) as image:
        assert image.format == "PNG"
        assert image.size == EXPECTED[name]

        dpi = image.info.get("dpi")
        assert dpi is not None
        assert all(
            abs(value - DPI) < 0.1
            for value in dpi
        )

        image.verify()

    print(
        f"\n{name}: "
        f"{EXPECTED[name][0]}x{EXPECTED[name][1]}"
    )

    print("SHA256:", sha256(path))

    return path


def prepare_metrics(data):
    market = data.research.market
    config = data.research.config["predictive"]

    threshold = float(
        config["classification_threshold"]
    )

    assert threshold == 0.5
    assert tuple(config["models"]) == MODELS

    assert len(market) == 6824
    assert market.index.is_unique
    assert market.index.is_monotonic_increasing

    assert set(market["target"].unique()) == {0, 1}

    assert market["fold"].value_counts().to_dict() == {
        2: 1706,
        3: 1706,
        4: 1706,
        5: 1706,
    }

    assert np.array_equal(
        market["fold"].to_numpy(),
        market["prediction_fold"].to_numpy(),
    )

    assert np.array_equal(
        market["lstm"].to_numpy(),
        market["probability"].to_numpy(),
    )

    for model in MODELS:
        p = market[model].to_numpy(dtype=float)

        assert np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()

    pooled = evaluate_models(
        market,
        models=MODELS,
        threshold=threshold,
    )

    labels = tuple(data.research.regime_labels)

    assert len(labels) == 22
    assert len(set(labels)) == 22

    tables = []

    for dimension in (
        *DIMENSIONS,
        "composite_regime",
    ):
        eligible_states = [
            state
            for dim, state in labels
            if dim == dimension
        ]

        if dimension == "composite_regime":
            states = tuple(sorted(
                set(market[dimension].unique())
            ))
        else:
            states = DIMENSIONS[dimension]

        table = evaluate_by_regime(
            market,
            regime_column=dimension,
            states=states,
            models=MODELS,
            threshold=threshold,
            minimum_observations=100,
        )

        table = table.loc[
            table["regime"].isin(eligible_states)
        ].copy()

        assert table[
            "eligible_for_comparison"
        ].all()

        tables.append(table)

    regimes = pd.concat(
        tables,
        ignore_index=True,
    )

    folds = evaluate_by_fold(
        market,
        models=MODELS,
        threshold=threshold,
        fold_column="prediction_fold",
    )

    assert len(pooled) == 4
    assert len(regimes) == 88
    assert len(folds) == 16

    assert not regimes.duplicated([
        "dimension", "regime", "model",
    ]).any()

    assert not folds.duplicated([
        "fold", "model",
    ]).any()

    assert regimes["roc_auc"].notna().all()
    assert folds["roc_auc"].notna().all()

    majority = pooled.loc[
        pooled["model"].eq("majority")
    ].iloc[0]

    assert np.isclose(
        majority["accuracy"],
        4414 / 6824,
    )

    assert np.isclose(
        majority["balanced_accuracy"],
        0.5,
    )

    assert np.isclose(
        majority["roc_auc"],
        0.5,
    )

    print("\n===== POOLED PREDICTIVE METRICS =====")

    print(pooled[[
        "model",
        "observations",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "roc_auc",
        "mcc",
        "predicted_positive_rate",
    ]].to_string(index=False))

    print("\n===== REGIME PREDICTIVE METRICS =====")

    print(regimes[[
        "dimension",
        "regime",
        "model",
        "observations",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "roc_auc",
        "mcc",
        "predicted_positive_rate",
    ]].to_string(index=False))

    print("\n===== FOLD PREDICTIVE METRICS =====")

    print(folds[[
        "fold",
        "model",
        "observations",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "roc_auc",
        "mcc",
        "predicted_positive_rate",
    ]].to_string(index=False))

    return pooled, regimes, folds


def plot_auc_by_regime(data, regimes, staging):
    fig, axes = plt.subplots(
        1, 2,
        figsize=(16, 10),
        gridspec_kw={
            "width_ratios": [1, 1.45],
        },
    )

    fig.subplots_adjust(
        left=0.15,
        right=0.96,
        top=0.84,
        bottom=0.13,
        wspace=0.62,
    )

    decorate(
        fig,
        "Predictive Performance by Market Regime",
        "ROC-AUC | Frozen predictions | "
        "22 eligible regimes | Descriptive estimates",
        data,
    )

    labels = tuple(data.research.regime_labels)

    simple = [
        pair for pair in labels
        if pair[0] != "composite_regime"
    ]

    composite = [
        pair for pair in labels
        if pair[0] == "composite_regime"
    ]

    images = []

    for ax, pairs, title in zip(
        axes,
        [simple, composite],
        ["Simple Regimes", "Composite Regimes"],
    ):
        matrix = []
        row_labels = []

        for dimension, regime in pairs:
            subset = regimes.loc[
                regimes["dimension"].eq(dimension)
                & regimes["regime"].eq(regime)
            ].set_index("model").reindex(MODELS)

            matrix.append(
                subset["roc_auc"].to_numpy(
                    dtype=float
                )
            )

            n = int(
                subset["observations"].iloc[0]
            )

            row_labels.append(
                f"{regime} (n={n:,})"
            )

        matrix = np.asarray(matrix)

        image = ax.imshow(
            matrix,
            cmap="RdBu",
            vmin=0,
            vmax=1,
            aspect="auto",
        )

        images.append(image)

        ax.set_title(
            title,
            fontsize=15,
            fontweight="bold",
            pad=14,
        )

        ax.set_xticks(
            range(len(MODELS)),
            [MODEL_LABELS[m] for m in MODELS],
            rotation=25,
            ha="right",
        )

        ax.set_yticks(
            range(len(row_labels)),
            row_labels,
            fontsize=9,
        )

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]

                color = (
                    "white"
                    if abs(value - 0.5) > 0.27
                    else "#0B1729"
                )

                ax.text(
                    j, i,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color=color,
                )

    cax = fig.add_axes([
        0.30, 0.075, 0.43, 0.018
    ])

    colorbar = fig.colorbar(
        images[-1],
        cax=cax,
        orientation="horizontal",
    )

    colorbar.set_ticks([
        0, 0.25, 0.5, 0.75, 1
    ])

    colorbar.set_label(
        "ROC-AUC | 0.50 = no discrimination"
    )

    return save_chart(
        fig, staging,
        "09_predictive_performance_by_regime.png",
    )


def plot_classification(data, regimes, staging):
    theme = data.configuration["theme"]
    colors = model_colors(theme)

    fig, axes = plt.subplots(
        2, 2,
        figsize=(16, 10),
    )

    fig.subplots_adjust(
        left=0.07,
        right=0.96,
        top=0.84,
        bottom=0.15,
        hspace=0.48,
        wspace=0.23,
    )

    decorate(
        fig,
        "Classification Performance by Market Regime",
        "Nine simple regimes | Four frozen models | "
        "Classification threshold: 0.50",
        data,
    )

    pairs = [
        (dimension, state)
        for dimension, states in DIMENSIONS.items()
        for state in states
    ]

    x = np.arange(len(pairs))
    width = 0.19

    for ax, (metric, title) in zip(
        axes.flat, METRICS.items()
    ):
        for j, model in enumerate(MODELS):
            values = []

            for dimension, state in pairs:
                row = regimes.loc[
                    regimes["dimension"].eq(dimension)
                    & regimes["regime"].eq(state)
                    & regimes["model"].eq(model)
                ]

                values.append(
                    float(row[metric].iloc[0])
                )

            offset = (
                j - (len(MODELS) - 1) / 2
            ) * width

            ax.bar(
                x + offset,
                values,
                width=width,
                color=colors[model],
                label=MODEL_LABELS[model],
            )

            for position, value in zip(
                x + offset, values
            ):
                if not np.isfinite(value):
                    ax.text(
                        position, 0.03,
                        "NA",
                        rotation=90,
                        fontsize=7,
                        ha="center",
                    )

        if metric in (
            "balanced_accuracy",
            "roc_auc",
        ):
            ax.axhline(
                0.5,
                color=theme["white"],
                linestyle="--",
                linewidth=0.9,
                alpha=0.7,
            )

        for boundary in (2.5, 5.5):
            ax.axvline(
                boundary,
                color=theme["muted"],
                linestyle=":",
                alpha=0.7,
            )

        ax.set_title(
            title,
            fontsize=15,
            fontweight="bold",
        )

        ax.set_ylim(0, 1.05)

        ax.set_xticks(
            x,
            [state.title() for _, state in pairs],
            rotation=25,
            ha="right",
        )

        ax.yaxis.set_major_formatter(
            PercentFormatter(1)
        )

        ax.grid(axis="y")
        ax.set_axisbelow(True)

    handles, legend_labels = (
        axes.flat[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.065),
        ncol=4,
        frameon=False,
    )

    return save_chart(
        fig, staging,
        "10_classification_performance_by_regime.png",
    )


def plot_roc_curves(data, regimes, staging):
    market = data.research.market
    theme = data.configuration["theme"]
    colors = model_colors(theme)

    fig, axes = plt.subplots(
        3, 3,
        figsize=(16, 12),
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.96,
        top=0.85,
        bottom=0.09,
        hspace=0.36,
        wspace=0.30,
    )

    decorate(
        fig,
        "ROC Curves by Market Regime",
        "Nine simple regimes | "
        "Historical validation observations | "
        "No threshold optimization",
        data,
    )

    for column, (dimension, states) in enumerate(
        DIMENSIONS.items()
    ):
        for row, state in enumerate(states):
            ax = axes[row, column]

            subset = market.loc[
                market[dimension].eq(state)
            ]

            y = subset["target"].to_numpy(
                dtype=np.int64
            )

            assert len(np.unique(y)) == 2

            ax.plot(
                [0, 1], [0, 1],
                linestyle="--",
                color=theme["white"],
                linewidth=0.9,
                alpha=0.6,
            )

            for model in MODELS:
                p = subset[model].to_numpy(
                    dtype=float
                )

                fpr, tpr, _ = roc_curve(y, p)

                observed_auc = float(
                    auc(fpr, tpr)
                )

                expected_auc = float(
                    regimes.loc[
                        regimes["dimension"].eq(dimension)
                        & regimes["regime"].eq(state)
                        & regimes["model"].eq(model),
                        "roc_auc",
                    ].iloc[0]
                )

                assert np.isclose(
                    observed_auc,
                    expected_auc,
                    atol=1e-12,
                    rtol=0,
                )

                ax.plot(
                    fpr,
                    tpr,
                    color=colors[model],
                    linewidth=(
                        2.0 if model == "lstm"
                        else 1.3
                    ),
                    linestyle=(
                        ":" if model == "majority"
                        else "--" if model == "historical"
                        else "-"
                    ),
                    label=(
                        f"{MODEL_LABELS[model]} "
                        f"{observed_auc:.3f}"
                    ),
                )

            ax.set_title(
                f"{DIMENSION_LABELS[dimension]}: "
                f"{state.title()} (n={len(y):,})",
                fontsize=12,
                fontweight="bold",
            )

            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

            ax.set_xticks([
                0, 0.25, 0.5, 0.75, 1
            ])

            ax.set_yticks([
                0, 0.25, 0.5, 0.75, 1
            ])

            if row == 2:
                ax.set_xlabel(
                    "False Positive Rate"
                )

            if column == 0:
                ax.set_ylabel(
                    "True Positive Rate"
                )

            ax.grid(True)

            ax.legend(
                loc="lower right",
                fontsize=8,
            )

    return save_chart(
        fig, staging,
        "11_roc_curves_by_market_regime.png",
    )


def plot_fold_performance(data, folds, staging):
    theme = data.configuration["theme"]
    colors = model_colors(theme)

    fig, axes = plt.subplots(
        2, 2,
        figsize=(16, 9),
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.96,
        top=0.82,
        bottom=0.15,
        hspace=0.40,
        wspace=0.24,
    )

    decorate(
        fig,
        "Predictive Performance by Validation Fold",
        "Folds 2-5 | 1,706 observations per fold | "
        "Frozen historical predictions",
        data,
    )

    for ax, (metric, title) in zip(
        axes.flat, METRICS.items()
    ):
        for model in MODELS:
            subset = folds.loc[
                folds["model"].eq(model)
            ].sort_values("fold")

            ax.plot(
                subset["fold"].to_numpy(),
                subset[metric].to_numpy(
                    dtype=float
                ),
                color=colors[model],
                marker="o",
                linewidth=(
                    2.5 if model == "lstm"
                    else 1.5
                ),
                linestyle=(
                    ":" if model == "majority"
                    else "--" if model == "historical"
                    else "-"
                ),
                label=MODEL_LABELS[model],
            )

        if metric in (
            "balanced_accuracy",
            "roc_auc",
        ):
            ax.axhline(
                0.5,
                color=theme["white"],
                linestyle="--",
                linewidth=0.9,
                alpha=0.6,
            )

        ax.set_title(
            title,
            fontsize=15,
            fontweight="bold",
        )

        ax.set_xticks(
            [2, 3, 4, 5],
            ["Fold 2", "Fold 3", "Fold 4", "Fold 5"],
        )

        ax.set_ylim(0, 1.05)

        ax.yaxis.set_major_formatter(
            PercentFormatter(1)
        )

        ax.grid(True)

    handles, legend_labels = (
        axes.flat[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.065),
        ncol=4,
        frameon=False,
    )

    return save_chart(
        fig, staging,
        "12_predictive_performance_by_fold.png",
    )


def main():
    print(
        "===== EXP005 PREDICTIVE "
        "PERFORMANCE DASHBOARD ====="
    )

    data = load_dashboard_inputs()

    configure_theme(data)

    verify_dashboard_inputs(data)

    assert ROOT.is_dir()

    existing = {
        path.name: sha256(path)
        for path in ROOT.glob("*.png")
        if path.name not in EXPECTED
    }

    assert len(existing) == 8

    pooled, regimes, folds = prepare_metrics(data)

    print("\n===== GENERATING CHARTS =====")

    with tempfile.TemporaryDirectory(
        prefix="exp005_predictive_",
        dir=ROOT.parent,
    ) as directory:

        staging = Path(directory)

        paths = [
            plot_auc_by_regime(
                data, regimes, staging
            ),
            plot_classification(
                data, regimes, staging
            ),
            plot_roc_curves(
                data, regimes, staging
            ),
            plot_fold_performance(
                data, folds, staging
            ),
        ]

        assert {
            path.name for path in paths
        } == set(EXPECTED)

        verify_dashboard_inputs(data)

        for name, digest in existing.items():
            assert sha256(ROOT / name) == digest

        for path in paths:
            path.replace(ROOT / path.name)

    for name, digest in existing.items():
        assert sha256(ROOT / name) == digest

    assert len(list(ROOT.glob("*.png"))) == 12

    verify_dashboard_inputs(data)

    print("\n===== FINAL VALIDATION =====")

    print("Historical observations: 6824")
    print("Predictive models: 4")
    print("Eligible regimes: 22")
    print("Pooled metric rows:", len(pooled))
    print("Regime metric rows:", len(regimes))
    print("Fold metric rows:", len(folds))
    print("New charts: 4")
    print("Total dashboard charts: 12")
    print("Existing charts unchanged: YES")
    print("Frozen input integrity: PASS")
    print("New model training: NO")
    print("New threshold optimization: NO")
    print("New bootstrap simulations: NO")
    print("Final holdout used: NO")

    print(
        "STATUS: BUILD 012 K.4.2.2 "
        "PREDICTIVE CHARTS GENERATED"
    )


if __name__ == "__main__":
    main()
