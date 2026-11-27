"""Evaluate out-of-sample model predictions on SPY."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import yaml

from atr_quant_ml.data import download_ohlcv
from atr_quant_ml.backtesting import run_backtest


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/backtest.yaml",
    )

    args = parser.parse_args()

    with open(
        args.config, encoding="utf-8"
    ) as file:
        cfg = yaml.safe_load(file)

    source = Path(cfg["predictions"]["directory"])
    output = Path(cfg["artifacts"]["directory"])

    output.mkdir(parents=True, exist_ok=True)

    files = [
        source / f"fold_{i}_predictions.csv"
        for i in range(1, 6)
    ]

    predictions = pd.concat([
        pd.read_csv(
            file,
            index_col=0,
            parse_dates=True,
        )
        for file in files
    ]).sort_index()

    if not predictions.index.is_unique:
        raise ValueError("Duplicate predictions")

    market = download_ohlcv(**cfg["market"])

    common = predictions.index.intersection(
        market.index
    )

    predictions = predictions.loc[common]

    if predictions.empty:
        raise ValueError("No common trading dates")

    strategies = {
        "Buy & Hold": pd.Series(
            1.0, index=predictions.index
        ),
        "Historical": predictions["historical"],
        "Logistic": predictions["logistic"],
        "ATR LSTM": predictions["lstm"],
    }

    results = {}
    curves = {}

    for name, probabilities in strategies.items():

        frame, metrics = run_backtest(
            market,
            probabilities,
            **cfg["strategy"],
            **cfg["execution"],
        )

        results[name] = metrics
        curves[name] = frame

        filename = name.lower().replace(" ", "_")

        frame.to_csv(
            output / f"{filename}_daily.csv"
        )

    summary = pd.DataFrame(results).T

    summary.to_csv(
        output / "performance_summary.csv"
    )

    print("=" * 70)
    print("ALGOTRADINGRESEARCH - ATR QUANT ML")
    print("OUT-OF-SAMPLE STRATEGY BACKTEST")
    print("=" * 70)

    print("Instrument:", cfg["market"]["symbol"])
    print("Start:", curves["ATR LSTM"].index.min())
    print("End:", curves["ATR LSTM"].index.max())

    print(summary[[
        "final_equity",
        "cagr",
        "annual_volatility",
        "max_drawdown",
        "sharpe",
        "sortino",
        "calmar",
        "market_exposure",
        "turnover",
    ]].round(4).to_string())

    plt.style.use("dark_background")

    colors = {
        "Buy & Hold": "#94a3b8",
        "Historical": "#eab308",
        "Logistic": "#f97316",
        "ATR LSTM": "#22d3ee",
    }

    fig, ax = plt.subplots(figsize=(14, 7))

    for name, frame in curves.items():

        ax.plot(
            frame.index,
            frame["equity"],
            label=name,
            color=colors[name],
            linewidth=1.6,
        )

    ax.set_title(
        "ATR QUANT ML | Out-of-Sample Equity Curves",
        fontsize=16,
        loc="left",
    )

    ax.set_ylabel("Portfolio value (USD)")
    ax.set_yscale("log")
    ax.grid(alpha=0.15)
    ax.legend()

    fig.text(
        0.01, 0.01,
        f"AlgoTradingResearch | Experiment {cfg['project']['experiment']} | "
        "Research simulation, net of modeled costs",
        fontsize=9,
        color="#94a3b8",
    )

    fig.tight_layout(rect=(0, 0.03, 1, 1))

    fig.savefig(
        output / "equity_curves.png",
        dpi=180,
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 6))

    for name, frame in curves.items():

        ax.plot(
            frame.index,
            frame["drawdown"] * 100,
            label=name,
            color=colors[name],
            linewidth=1.2,
        )

    ax.set_title(
        "ATR QUANT ML | Portfolio Drawdowns",
        fontsize=16,
        loc="left",
    )

    ax.set_ylabel("Drawdown (%)")
    ax.grid(alpha=0.15)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output / "drawdowns.png",
        dpi=180,
    )

    plt.close(fig)

    print("\nArtifacts:", output.resolve())
    print("STATUS: BACKTEST COMPLETED")


if __name__ == "__main__":
    main()
