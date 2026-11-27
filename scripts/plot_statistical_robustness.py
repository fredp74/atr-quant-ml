"""Statistical research dashboard.

AlgoTradingResearch - ATR Quant ML
BUILD 010
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("artifacts/statistical_robustness/full")
OUTPUT = ROOT / "charts"

OUTPUT.mkdir(parents=True, exist_ok=True)

summary = pd.read_csv(ROOT / "statistical_summary.csv")
tests = pd.read_csv(ROOT / "hypothesis_tests.csv")

metadata = json.loads(
    (ROOT / "research_metadata.json")
    .read_text(encoding="utf-8")
)

assert metadata["profile"] == "full"
assert metadata["total_replications"] == 540000
assert len(summary) == 270
assert len(tests) == 162
assert summary["invalid_replications"].sum() == 0
assert not metadata["final_holdout_used"]

EXPERIMENTS = ["EXP001", "EXP002", "EXP003"]

BENCHMARKS = [
    "Buy & Hold",
    "Exposure Matched",
    "Volatility Matched",
]

COLORS = {
    "EXP001": "#64748b",
    "EXP002": "#d97706",
    "EXP003": "#0891b2",
}

METRICS = {
    "cagr_difference": (
        "CAGR Difference",
        "Percentage points",
        100,
    ),
    "sharpe_difference": (
        "Sharpe Ratio Difference",
        "Sharpe difference",
        1,
    ),
    "alpha": (
        "Annualized Regression Alpha",
        "Annualized alpha (%)",
        100,
    ),
    "beta": (
        "Regression Beta",
        "Beta",
        1,
    ),
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8fafc",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
    "axes.titleweight": "bold",
    "axes.labelcolor": "#334155",
    "text.color": "#0f172a",
    "grid.alpha": 0.25,
    "savefig.dpi": 180,
})


def save(fig, filename):
    fig.savefig(
        OUTPUT / filename,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print("CREATED:", filename)


def footer(fig, text):
    fig.text(
        0.5,
        0.015,
        text,
        ha="center",
        fontsize=8,
        color="#64748b",
    )


def reference_data(metric):
    rows = summary.loc[
        summary["metric"].eq(metric)
        & summary["method"].eq("stationary")
        & summary["block_size"].eq(63)
    ].copy()

    rows = rows.set_index(
        ["experiment", "benchmark"]
    )

    assert rows.index.is_unique

    order = pd.MultiIndex.from_product(
        [EXPERIMENTS, BENCHMARKS],
        names=["experiment", "benchmark"],
    )

    rows = rows.reindex(order).reset_index()

    assert len(rows) == 9
    assert rows["observed"].notna().all()

    return rows


def draw_interval(ax, y, row, scale, color):
    point = row["observed"] * scale
    lower = row["ci_lower"] * scale
    upper = row["ci_upper"] * scale

    ax.hlines(
        y, lower, upper,
        color=color,
        linewidth=2.5,
    )

    ax.vlines(
        [lower, upper],
        y - 0.10,
        y + 0.10,
        color=color,
        linewidth=1.5,
    )

    ax.scatter(
        point, y,
        color=color,
        s=42,
        zorder=3,
    )


def forest_plot(metric, filename):
    title, xlabel, scale = METRICS[metric]

    rows = reference_data(metric)

    fig, ax = plt.subplots(figsize=(12, 7))

    positions = np.arange(len(rows))

    for y, (_, row) in zip(
        positions, rows.iterrows()
    ):
        draw_interval(
            ax,
            y,
            row,
            scale,
            COLORS[row["experiment"]],
        )

    labels = [
        f"{row.experiment} | {row.benchmark}"
        for row in rows.itertuples()
    ]

    ax.set_yticks(positions, labels)
    ax.invert_yaxis()

    reference = 1 if metric == "beta" else 0

    ax.axvline(
        reference,
        color="#334155",
        linestyle="--",
        linewidth=1.2,
    )

    ax.set_xlabel(xlabel)
    ax.grid(axis="x")

    ax.set_title(
        "Stationary Bootstrap | Mean Block 63",
        fontsize=11,
        pad=14,
    )

    fig.suptitle(
        f"ATR Quant ML - {title}",
        fontsize=17,
        fontweight="bold",
    )

    footer(
        fig,
        "AlgoTradingResearch | BUILD 010 | "
        "10,000 replications per configuration | "
        "Marginal 95% percentile intervals",
    )

    fig.tight_layout(rect=[0, 0.05, 1, 0.94])

    save(fig, filename)


def holm_heatmap():
    configurations = [
        (method, block)
        for method in ["moving", "stationary"]
        for block in [21, 63, 126]
    ]

    pairs = [
        (experiment, benchmark)
        for experiment in EXPERIMENTS
        for benchmark in BENCHMARKS
    ]

    metrics = [
        "cagr_difference",
        "sharpe_difference",
        "alpha",
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(19, 8),
        sharey=True,
    )

    for ax, metric in zip(axes, metrics):

        matrix = np.empty((9, 6))

        for i, (experiment, benchmark) in enumerate(pairs):
            for j, (method, block) in enumerate(configurations):

                row = tests.loc[
                    tests["experiment"].eq(experiment)
                    & tests["benchmark"].eq(benchmark)
                    & tests["metric"].eq(metric)
                    & tests["method"].eq(method)
                    & tests["block_size"].eq(block)
                ]

                assert len(row) == 1

                matrix[i, j] = row["p_adjusted"].iloc[0]

        image = ax.imshow(
            matrix,
            cmap="viridis_r",
            vmin=0,
            vmax=1,
            aspect="auto",
        )

        for i in range(9):
            for j in range(6):

                value = matrix[i, j]

                ax.text(
                    j, i,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=(
                        "white"
                        if value > 0.55
                        else "#0f172a"
                    ),
                )

        ax.set_xticks(
            range(6),
            [
                f"{method[0].upper()}{block}"
                for method, block in configurations
            ],
        )

        ax.set_yticks(
            range(9),
            [f"{e} | {b}" for e, b in pairs],
        )

        ax.set_title(METRICS[metric][0])

    cax = fig.add_axes([0.935, 0.15, 0.012, 0.65])

    fig.colorbar(
        image,
        cax=cax,
        label="Holm-adjusted p-value",
    )

    fig.suptitle(
        "ATR Quant ML - Multiple Testing Heatmap",
        fontsize=18,
        fontweight="bold",
    )

    footer(
        fig,
        "M = Moving Block | S = Stationary | "
        "Three separate families of 54 tests | "
        "Significance threshold: 0.05",
    )

    fig.subplots_adjust(
        left=0.19,
        right=0.91,
        bottom=0.10,
        top=0.86,
        wspace=0.12,
    )

    save(fig, "05_holm_pvalue_heatmap.png")


def bootstrap_sensitivity():
    metrics = [
        "cagr_difference",
        "sharpe_difference",
        "alpha",
    ]

    fig, axes = plt.subplots(
        3, 3,
        figsize=(16, 13),
    )

    for i, metric in enumerate(metrics):

        title, xlabel, scale = METRICS[metric]

        for j, benchmark in enumerate(BENCHMARKS):

            ax = axes[i, j]

            rows = summary.loc[
                summary["experiment"].eq("EXP003")
                & summary["benchmark"].eq(benchmark)
                & summary["metric"].eq(metric)
            ].sort_values(["method", "block_size"])

            assert len(rows) == 6

            labels = []

            for y, (_, row) in enumerate(rows.iterrows()):

                color = (
                    "#0891b2"
                    if row["method"] == "moving"
                    else "#6366f1"
                )

                draw_interval(
                    ax, y, row, scale, color
                )

                labels.append(
                    f"{row['method']} {row['block_size']}"
                )

            ax.set_yticks(range(6), labels)
            ax.invert_yaxis()

            ax.axvline(
                0,
                linestyle="--",
                color="#334155",
            )

            ax.set_xlabel(xlabel)
            ax.grid(axis="x")

            ax.set_title(
                f"{benchmark}\n{title}",
                fontsize=11,
            )

    fig.suptitle(
        "EXP003 - Bootstrap Configuration Sensitivity",
        fontsize=18,
        fontweight="bold",
    )

    footer(
        fig,
        "AlgoTradingResearch | BUILD 010 | "
        "Six dependent configurations | "
        "Marginal 95% intervals",
    )

    fig.tight_layout(rect=[0, 0.04, 1, 0.95])

    save(fig, "06_exp003_bootstrap_sensitivity.png")


def compact_lstm_dashboard():
    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 10),
    )

    for ax, metric in zip(
        axes.flat,
        METRICS,
    ):
        title, xlabel, scale = METRICS[metric]

        rows = reference_data(metric)

        rows = rows.loc[
            rows["experiment"].eq("EXP003")
        ]

        for y, (_, row) in enumerate(rows.iterrows()):

            draw_interval(
                ax, y, row, scale, "#0891b2"
            )

        ax.set_yticks(
            range(3),
            rows["benchmark"].tolist(),
        )

        ax.invert_yaxis()

        ax.axvline(
            1 if metric == "beta" else 0,
            linestyle="--",
            color="#334155",
        )

        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(axis="x")

    fig.suptitle(
        "ATR Quant ML - EXP003 Statistical Dashboard",
        fontsize=19,
        fontweight="bold",
    )

    footer(
        fig,
        "Stationary Bootstrap | Mean Block 63 | "
        "10,000 replications | Exploratory inference | "
        "Final holdout reserved",
    )

    fig.tight_layout(rect=[0, 0.05, 1, 0.94])

    save(fig, "07_exp003_statistical_dashboard.png")


def main():
    print("=" * 76)
    print("ATR QUANT ML - STATISTICAL RESEARCH DASHBOARD")
    print("=" * 76)

    forest_plot(
        "cagr_difference",
        "01_cagr_difference_forest.png",
    )

    forest_plot(
        "sharpe_difference",
        "02_sharpe_difference_forest.png",
    )

    forest_plot(
        "alpha",
        "03_alpha_forest.png",
    )

    forest_plot(
        "beta",
        "04_beta_forest.png",
    )

    holm_heatmap()
    bootstrap_sensitivity()
    compact_lstm_dashboard()

    print("\nCharts directory:", OUTPUT)
    print("STATUS: STATISTICAL DASHBOARD COMPLETED")


if __name__ == "__main__":
    main()
