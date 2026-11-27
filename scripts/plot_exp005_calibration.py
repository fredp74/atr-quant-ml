"""EXP005 probability calibration dashboard.

ATR Quant ML - BUILD 012 K.5.2.
AlgoTradingResearch.
"""

import argparse
import importlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import brier_score_loss

from atr_quant_ml.regimes.predictive_data import MODELS


NAVY = "#0B1729"
PANEL = "#13243A"
CYAN = "#22D3EE"
ORANGE = "#F59E0B"
WHITE = "#F1F5F9"
MUTED = "#94A3B8"
GREEN = "#34D399"
RED = "#FB7185"
GRID = "#30445C"

COLORS = {
    "majority": MUTED,
    "historical": GREEN,
    "logistic": ORANGE,
    "lstm": CYAN,
}

FILENAMES = (
    "13_probability_reliability.png",
    "14_regime_calibration.png",
    "15_probability_distribution.png",
)

EDGES = np.linspace(0, 1, 11)


def load_contract():

    for path in sorted(Path("scripts").glob("*.py")):

        source = path.read_text(encoding="utf-8-sig")

        if (
            "def load_dashboard_inputs(" in source
            and "def verify_dashboard_inputs(" in source
        ):
            return importlib.import_module(path.stem)

    raise RuntimeError("Dashboard data contract not found")


def configure_style():

    plt.rcParams.update({
        "figure.facecolor": NAVY,
        "axes.facecolor": PANEL,
        "axes.edgecolor": GRID,
        "axes.labelcolor": WHITE,
        "axes.titlecolor": WHITE,
        "text.color": WHITE,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": GRID,
        "grid.alpha": 0.6,
        "font.size": 11,
        "legend.facecolor": PANEL,
        "legend.edgecolor": GRID,
        "savefig.facecolor": NAVY,
        "savefig.dpi": 300,
    })


def reliability(target, probability):

    y = np.asarray(target, dtype=float)
    p = np.asarray(probability, dtype=float)

    assert len(y) == len(p) > 0
    assert np.isin(y, [0, 1]).all()
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    bins = np.searchsorted(
        EDGES[1:-1],
        p,
        side="right",
    )

    rows = []

    for i in range(10):

        mask = bins == i
        n = int(mask.sum())

        rows.append({
            "bin": i + 1,
            "observations": n,
            "mean_probability": (
                float(p[mask].mean()) if n else np.nan
            ),
            "observed_frequency": (
                float(y[mask].mean()) if n else np.nan
            ),
        })

    table = pd.DataFrame(rows)

    table["absolute_gap"] = (
        table["mean_probability"]
        - table["observed_frequency"]
    ).abs()

    assert table["observations"].sum() == len(y)

    return table


def expected_calibration_error(table):

    occupied = table.loc[
        table["observations"] > 0
    ]

    return float(np.average(
        occupied["absolute_gap"],
        weights=occupied["observations"],
    ))


def decorate(fig, title, subtitle):

    fig.suptitle(
        title,
        fontsize=23,
        fontweight="bold",
        y=0.965,
    )

    fig.text(
        0.5, 0.91,
        subtitle,
        ha="center",
        color=MUTED,
        fontsize=11,
    )

    fig.text(
        0.03, 0.025,
        "ATR QUANT ML | EXP005 | BUILD 012",
        color=CYAN,
        fontsize=10,
        fontweight="bold",
    )

    fig.text(
        0.97, 0.025,
        "Exploratory research | Algotradingresearch.com",
        ha="right",
        color=MUTED,
        fontsize=9,
    )


def save_chart(fig, path):

    try:

        if path.exists():
            raise FileExistsError(path)

        fig.savefig(path, dpi=300)

        assert path.stat().st_size > 0

        print("Generated:", path)

    finally:

        plt.close(fig)


def plot_reliability(frame, output):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(16, 8),
    )

    for ax, models in zip(
        axes,
        [
            MODELS,
            ("historical", "lstm"),
        ],
    ):

        ax.plot(
            [0, 1], [0, 1],
            linestyle="--",
            color=MUTED,
            label="Perfect calibration",
        )

        for model in models:

            table = reliability(
                frame["target"],
                frame[model],
            )

            ece = expected_calibration_error(table)

            occupied = table.loc[
                table["observations"] > 0
            ]

            ax.plot(
                occupied["mean_probability"],
                occupied["observed_frequency"],
                marker="o",
                linewidth=2,
                color=COLORS[model],
                label=f"{model.upper()} | ECE {ece:.3f}",
            )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed up frequency")
        ax.grid(True)
        ax.legend(loc="lower right", fontsize=9)

    axes[0].set_title("All predictive models")
    axes[1].set_title("LSTM vs historical benchmark")

    decorate(
        fig,
        "Probability Reliability",
        "6,824 historical observations | "
        "10 equal-width probability bins",
    )

    fig.subplots_adjust(
        left=0.07,
        right=0.96,
        bottom=0.13,
        top=0.84,
        wspace=0.25,
    )

    save_chart(fig, output / FILENAMES[0])


def regime_metrics(frame, labels):

    rows = []

    for dimension, regime in labels:

        subset = frame.loc[
            frame[dimension].eq(regime)
        ]

        assert len(subset) >= 100

        y = subset["target"]

        historical = brier_score_loss(
            y,
            subset["historical"],
        )

        lstm = brier_score_loss(
            y,
            subset["lstm"],
        )

        assert historical > 0

        rows.append({
            "dimension": dimension,
            "regime": regime,
            "observations": len(subset),
            "brier_skill_score": 1 - lstm / historical,
            "historical_ece": expected_calibration_error(
                reliability(y, subset["historical"])
            ),
            "lstm_ece": expected_calibration_error(
                reliability(y, subset["lstm"])
            ),
        })

    result = pd.DataFrame(rows)

    assert len(result) == 22

    return result


def plot_regime_calibration(frame, labels, output):

    table = regime_metrics(frame, labels)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(18, 12),
        sharey=True,
        gridspec_kw={"width_ratios": [1, 1]},
    )

    y = np.arange(len(table))
    skill = table["brier_skill_score"] * 100

    axes[0].barh(
        y,
        skill,
        color=[
            GREEN if value >= 0 else RED
            for value in skill
        ],
    )

    axes[0].axvline(0, color=WHITE, linewidth=1)

    axes[0].set_yticks(
        y,
        [
            f"{r.regime}  (n={r.observations:,})"
            for r in table.itertuples()
        ],
    )

    axes[0].set_xlabel("Brier Skill Score (%)")
    axes[0].set_title("LSTM vs historical benchmark")
    axes[0].invert_yaxis()

    axes[1].barh(
        y - 0.18,
        table["historical_ece"] * 100,
        height=0.34,
        color=GREEN,
        label="Historical",
    )

    axes[1].barh(
        y + 0.18,
        table["lstm_ece"] * 100,
        height=0.34,
        color=CYAN,
        label="LSTM",
    )

    axes[1].set_xlabel("Expected Calibration Error (%)")
    axes[1].set_title("Calibration error by regime")
    axes[1].legend(loc="lower right")

    for ax in axes:
        ax.grid(axis="x")

    decorate(
        fig,
        "Regime-Conditioned Calibration",
        "22 eligible regimes | Minimum 100 observations | "
        "Descriptive comparisons",
    )

    fig.subplots_adjust(
        left=0.26,
        right=0.97,
        bottom=0.09,
        top=0.86,
        wspace=0.12,
    )

    save_chart(fig, output / FILENAMES[1])


def plot_probability_distribution(frame, output):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(16, 10),
        sharex=True,
        sharey=True,
    )

    for ax, model in zip(axes.flat, MODELS):

        table = reliability(
            frame["target"],
            frame[model],
        )

        percentages = (
            table["observations"] / len(frame) * 100
        )

        ax.bar(
            EDGES[:-1] + 0.05,
            percentages,
            width=0.085,
            color=COLORS[model],
        )

        ax.axvline(
            0.5,
            color=WHITE,
            linestyle="--",
            linewidth=1,
            label="Classification threshold",
        )

        occupied = int(
            table["observations"].gt(0).sum()
        )

        ax.set_title(
            f"{model.upper()} | "
            f"{occupied}/10 occupied bins"
        )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 105)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observations (%)")
        ax.grid(axis="y")
        ax.legend(fontsize=8)

    decorate(
        fig,
        "Predictive Probability Distribution",
        "Frozen probabilities | Common bins | "
        "No recalibration",
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.96,
        bottom=0.10,
        top=0.85,
        hspace=0.35,
        wspace=0.20,
    )

    save_chart(fig, output / FILENAMES[2])


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
    )

    args = parser.parse_args()

    output = args.output

    assert output.is_dir()

    for filename in FILENAMES:

        if (output / filename).exists():
            raise FileExistsError(output / filename)

    contract = load_contract()

    data = contract.load_dashboard_inputs()

    frame = data.research.market

    assert len(frame) == 6824
    assert len(MODELS) == 4
    assert len(data.research.regime_labels) == 22

    expected_counts = {
        "majority": [0] * 9 + [6824],
        "historical": [0] * 6 + [6824, 0, 0, 0],
        "logistic": [
            35, 105, 209, 305, 591,
            1241, 1707, 1427, 870, 334,
        ],
        "lstm": [
            0, 0, 0, 0, 372,
            3506, 2889, 57, 0, 0,
        ],
    }

    expected_ece = {
        "majority": 0.353165,
        "historical": 0.024363,
        "logistic": 0.142532,
        "lstm": 0.056437,
    }

    for model in MODELS:

        table = reliability(
            frame["target"],
            frame[model],
        )

        np.testing.assert_array_equal(
            table["observations"],
            expected_counts[model],
        )

        np.testing.assert_allclose(
            expected_calibration_error(table),
            expected_ece[model],
            rtol=0,
            atol=1e-6,
        )

    print("Calibration diagnostic parity: PASS")

    configure_style()

    plot_reliability(frame, output)

    plot_regime_calibration(
        frame,
        data.research.regime_labels,
        output,
    )

    plot_probability_distribution(frame, output)

    contract.verify_dashboard_inputs(data)

    print()
    print("===== FINAL VALIDATION =====")
    print("Historical observations:", len(frame))
    print("Predictive models:", len(MODELS))
    print("Eligible regimes:", len(data.research.regime_labels))
    print("Generated charts:", len(FILENAMES))
    print("Rendering DPI: 300")
    print("Calibration diagnostic parity: PASS")
    print("Frozen input integrity: PASS")
    print("Model retraining: NO")
    print("Probability recalibration: NO")
    print("Threshold optimization: NO")
    print("Final holdout used: NO")
    print("STATUS: BUILD 012 K.5.2 CALIBRATION CHARTS GENERATED")


if __name__ == "__main__":
    main()
