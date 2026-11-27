"""ATR Quant ML - Transaction Cost Sensitivity."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from atr_quant_ml.backtesting.sensitivity import (
    evaluate_cost,
    validate_reference,
)


COLORS = {
    "ATR LSTM": "#22d3ee",
    "Buy & Hold": "#94a3b8",
    "Exposure Matched": "#eab308",
    "Volatility Matched": "#a78bfa",
}


def plot_sensitivity(
    summary,
    metric,
    ylabel,
    filename,
    output,
    reference,
    scale=1.0,
):
    plt.style.use("dark_background")

    experiments = summary["experiment"].unique()

    fig, axes = plt.subplots(
        1,
        len(experiments),
        figsize=(18, 5.5),
        sharey=True,
        squeeze=False,
    )

    fig.patch.set_facecolor("black")

    for ax, experiment in zip(axes[0], experiments):
        subset = summary[
            summary["experiment"] == experiment
        ]

        for strategy, group in subset.groupby("strategy"):
            group = group.sort_values("cost_bps")

            ax.plot(
                group["cost_bps"],
                group[metric] * scale,
                color=COLORS.get(strategy),
                label=strategy,
                marker="o",
                markersize=4,
                linewidth=1.8,
            )

        ax.axvline(
            reference,
            color="white",
            linestyle="--",
            alpha=0.35,
        )

        ax.set_title(experiment)
        ax.set_xlabel("Transaction cost (bps)")
        ax.grid(alpha=0.18)
        ax.set_facecolor("black")

    axes[0, 0].set_ylabel(ylabel)
    axes[0, -1].legend(fontsize=8)

    fig.suptitle(
        f"ATR QUANT ML | {ylabel} Sensitivity",
        fontsize=17,
        x=0.06,
        ha="left",
    )

    fig.text(
        0.02,
        0.015,
        "AlgoTradingResearch | BUILD 009 | "
        "Fixed positions and ex-post benchmark allocations",
        color="#94a3b8",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.05, 1, 0.92))

    fig.savefig(
        output / filename,
        dpi=180,
        facecolor="black",
        bbox_inches="tight",
    )

    plt.close(fig)


def analyze_crossings(summary):
    rows = []

    for experiment, group in summary.groupby("experiment"):
        pivot = group.pivot(
            index="cost_bps",
            columns="strategy",
            values="cagr",
        ).sort_index()

        for benchmark in pivot.columns:
            if benchmark == "ATR LSTM":
                continue

            difference = (
                pivot["ATR LSTM"] - pivot[benchmark]
            )

            costs = difference.index.to_numpy(dtype=float)
            values = difference.to_numpy(dtype=float)

            crossings = []

            for x, y in zip(costs, values):
                if np.isclose(y, 0, atol=1e-12, rtol=0):
                    crossings.append(float(x))

            for i in range(len(costs) - 1):
                x1, x2 = costs[i:i + 2]
                y1, y2 = values[i:i + 2]

                if y1 * y2 < 0:
                    crossing = (
                        x1 - y1 * (x2 - x1) / (y2 - y1)
                    )

                    crossings.append(float(crossing))

            if crossings:
                status = "CROSSING_ON_GRID_OR_INTERPOLATED"
            elif (values < 0).all():
                status = "LSTM_BELOW_AT_ALL_TESTED_COSTS"
            elif (values > 0).all():
                status = "LSTM_ABOVE_AT_ALL_TESTED_COSTS"
            else:
                status = "NO_RESOLVED_CROSSING"

            rows.append({
                "experiment": experiment,
                "benchmark": benchmark,
                "status": status,
                "zero_cost_cagr_difference": difference.get(
                    0, np.nan
                ),
                "reference_cagr_difference": difference.get(
                    7, np.nan
                ),
                "estimated_crossings_bps": ";".join(
                    f"{x:.4f}"
                    for x in sorted(set(crossings))
                ),
            })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/transaction_costs.yaml",
    )

    args = parser.parse_args()

    cfg = yaml.safe_load(
        Path(args.config).read_text(encoding="utf-8")
    )

    source = Path(cfg["source"]["directory"])
    output = Path(cfg["artifacts"]["directory"])

    reference = cfg["execution"]["reference_cost_bps"]
    capital = cfg["execution"]["initial_capital"]
    costs = cfg["sensitivity"]["cost_bps"]

    print("=" * 76)
    print("ALGOTRADINGRESEARCH - ATR QUANT ML")
    print("BUILD 009 | TRANSACTION COST SENSITIVITY")
    print("=" * 76)

    datasets = {}

    # Validate all archived data before running simulations.
    for experiment in cfg["experiments"]:
        reference_dates = None
        reference_asset = None

        for strategy, filename in cfg["benchmarks"].items():
            path = source / experiment / filename

            daily = pd.read_csv(
                path,
                parse_dates=["Date"],
            ).set_index("Date")

            if (
                not daily.index.is_unique
                or not daily.index.is_monotonic_increasing
            ):
                raise ValueError(f"Invalid dates: {path}")

            if reference_dates is None:
                reference_dates = daily.index
                reference_asset = daily["asset_return"]
            else:
                if not daily.index.equals(reference_dates):
                    raise ValueError(f"Date mismatch: {path}")

                np.testing.assert_allclose(
                    daily["asset_return"],
                    reference_asset,
                    rtol=1e-8,
                    atol=1e-10,
                )

            validate_reference(
                daily,
                reference,
                capital,
            )

            datasets[(experiment, strategy)] = daily

            print(
                f"{experiment} | {strategy:20s} "
                f"| REFERENCE PASSED | {len(daily)} rows"
            )

    output.mkdir(parents=True, exist_ok=True)

    rows = []

    for (experiment, strategy), daily in datasets.items():
        for cost in costs:
            _, metrics = evaluate_cost(
                daily,
                cost,
                reference,
                capital,
            )

            rows.append({
                "experiment": experiment,
                "strategy": strategy,
                **metrics,
            })

    summary = pd.DataFrame(rows)

    summary.to_csv(
        output / "performance_summary.csv",
        index=False,
    )

    crossings = analyze_crossings(summary)

    crossings.to_csv(
        output / "break_even_analysis.csv",
        index=False,
    )

    plots = [
        ("cagr", "CAGR (%)", "cagr_sensitivity.png", 100),
        ("sharpe", "Sharpe Ratio", "sharpe_sensitivity.png", 1),
        ("max_drawdown", "Drawdown (%)", "drawdown_sensitivity.png", 100),
        ("final_equity", "Final Equity (USD)", "equity_sensitivity.png", 1),
    ]

    for metric, ylabel, filename, scale in plots:
        plot_sensitivity(
            summary,
            metric,
            ylabel,
            filename,
            output,
            reference,
            scale,
        )

    print("\nLSTM TRANSACTION COST SENSITIVITY")

    lstm = summary[
        summary["strategy"] == "ATR LSTM"
    ]

    columns = [
        "experiment",
        "cost_bps",
        "final_equity",
        "cagr",
        "sharpe",
        "max_drawdown",
        "turnover",
    ]

    print(
        lstm[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nBREAK-EVEN DIAGNOSTICS")
    print(crossings.to_string(index=False))

    print(f"\nSimulations: {len(summary)}")
    print(f"Artifacts: {output.resolve()}")
    print("STATUS: COST SENSITIVITY COMPLETED")


if __name__ == "__main__":
    main()
