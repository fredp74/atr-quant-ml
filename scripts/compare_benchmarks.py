"""Compare ATR LSTM experiments against passive allocations."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from atr_quant_ml.backtesting.comparison import (
    passive_allocation,
    volatility_matched_weight,
)

from atr_quant_ml.risk.metrics import performance_metrics


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/benchmarks.yaml",
    )

    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    output = Path(cfg["artifacts"]["directory"])
    output.mkdir(parents=True, exist_ok=True)

    execution = cfg["execution"]
    capital = execution["initial_capital"]

    consolidated = []
    diagnostics = []

    plt.style.use("dark_background")

    print("=" * 80)
    print("ALGOTRADINGRESEARCH - ATR QUANT ML")
    print("EXPOSURE-MATCHED BENCHMARK ENGINE")
    print("=" * 80)

    for experiment, directory in cfg["experiments"].items():

        source = Path(directory)

        lstm = pd.read_csv(
            source / "atr_lstm_daily.csv",
            index_col=0,
            parse_dates=True,
        ).sort_index()

        buy_hold = pd.read_csv(
            source / "buy_&_hold_daily.csv",
            index_col=0,
            parse_dates=True,
        ).sort_index()

        if not lstm.index.equals(buy_hold.index):
            raise ValueError(
                f"{experiment}: benchmark dates mismatch"
            )

        if not np.allclose(
            lstm["asset_return"],
            buy_hold["asset_return"],
        ):
            raise ValueError(
                f"{experiment}: asset returns mismatch"
            )

        asset_returns = lstm["asset_return"]

        exposure = float(
            lstm["position"].abs().mean()
        )

        volatility_weight = volatility_matched_weight(
            asset_returns,
            lstm["net_return"],
            cfg["benchmarks"]["max_allocation"],
        )

        allocations = {
            f"Passive {weight:.0%}": weight
            for weight in cfg["benchmarks"]["fixed_allocations"]
        }

        allocations["Exposure Matched"] = exposure
        allocations["Volatility Matched"] = volatility_weight

        curves = {
            "Buy & Hold": buy_hold,
            "ATR LSTM": lstm,
        }

        results = {}

        for name, frame in curves.items():

            metrics = performance_metrics(
                frame["net_return"],
                capital,
            )

            metrics["market_exposure"] = float(
                frame["position"].abs().mean()
            )

            metrics["turnover"] = float(
                frame["turnover"].sum()
            )

            results[name] = metrics

        for name, allocation in allocations.items():

            frame, metrics = passive_allocation(
                asset_returns,
                allocation,
                **execution,
            )

            curves[name] = frame
            results[name] = metrics

        summary = pd.DataFrame(results).T

        print(f"\n{experiment}")
        print("Start:", lstm.index.min())
        print("End:", lstm.index.max())
        print(f"LSTM exposure: {exposure:.2%}")
        print(f"Volatility weight: {volatility_weight:.2%}")

        columns = [
            "final_equity",
            "cagr",
            "annual_volatility",
            "max_drawdown",
            "sharpe",
            "calmar",
            "market_exposure",
            "turnover",
        ]

        print(summary[columns].round(4).to_string())

        folder = output / experiment
        folder.mkdir(parents=True, exist_ok=True)

        summary.to_csv(
            folder / "performance_summary.csv"
        )

        for name, frame in curves.items():

            filename = (
                name.lower()
                .replace(" ", "_")
                .replace("&", "and")
                .replace("%", "pct")
            )

            frame.to_csv(
                folder / f"{filename}_daily.csv"
            )

        for benchmark in [
            "Exposure Matched",
            "Volatility Matched",
        ]:

            diagnostics.append({
                "experiment": experiment,
                "benchmark": benchmark,
                "lstm_cagr": summary.loc["ATR LSTM", "cagr"],
                "benchmark_cagr": summary.loc[benchmark, "cagr"],
                "cagr_difference": (
                    summary.loc["ATR LSTM", "cagr"]
                    - summary.loc[benchmark, "cagr"]
                ),
                "sharpe_difference": (
                    summary.loc["ATR LSTM", "sharpe"]
                    - summary.loc[benchmark, "sharpe"]
                ),
                "drawdown_difference": (
                    summary.loc["ATR LSTM", "max_drawdown"]
                    - summary.loc[benchmark, "max_drawdown"]
                ),
            })

        summary.index.name = "strategy"

        consolidated.append(
            summary.reset_index().assign(
                experiment=experiment
            )
        )

        colors = {
            "Buy & Hold": "#94a3b8",
            "ATR LSTM": "#22d3ee",
            "Exposure Matched": "#eab308",
            "Volatility Matched": "#a78bfa",
        }

        for metric, filename, ylabel in [
            ("equity", "equity_curves.png", "Portfolio value (USD)"),
            ("drawdown", "drawdowns.png", "Drawdown (%)"),
        ]:

            fig, ax = plt.subplots(figsize=(14, 7))

            for name, color in colors.items():

                values = curves[name][metric]

                if metric == "drawdown":
                    values = values * 100

                ax.plot(
                    values.index,
                    values,
                    label=name,
                    color=color,
                    linewidth=1.5,
                )

            ax.set_title(
                f"ATR QUANT ML | {experiment} | {ylabel}",
                loc="left",
                fontsize=16,
            )

            ax.set_ylabel(ylabel)

            if metric == "equity":
                ax.set_yscale("log")

            ax.grid(alpha=0.15)
            ax.legend()

            fig.text(
                0.01,
                0.01,
                "AlgoTradingResearch | Ex-post benchmark diagnostics",
                color="#94a3b8",
                fontsize=9,
            )

            fig.tight_layout(rect=(0, 0.03, 1, 1))

            fig.savefig(
                folder / filename,
                dpi=180,
            )

            plt.close(fig)

    pd.concat(
        consolidated,
        ignore_index=True,
    ).to_csv(
        output / "performance_summary.csv",
        index=False,
    )

    report = pd.DataFrame(diagnostics)

    report.to_csv(
        output / "exposure_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 80)
    print("LSTM VALUE-ADDED DIAGNOSTICS")
    print("=" * 80)
    print(report.round(4).to_string(index=False))

    print("\nArtifacts:", output.resolve())
    print("STATUS: BENCHMARK COMPARISON COMPLETED")


if __name__ == "__main__":
    main()
