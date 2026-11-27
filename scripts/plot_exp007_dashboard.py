"""ATR Quant ML | BUILD 014 | EXP007.

Reserved historical holdout research dashboard.
AlgoTradingResearch.com
"""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.calibration import calibration_curve
from exp005_dashboard_style import new_figure, save_chart


ROOT = Path("artifacts/final_holdout/EXP007")
SOURCE = ROOT / "evaluation"
OUTPUT = ROOT / "dashboard"
STAGING = ROOT / "dashboard.tmp"

CYAN = "#22D3EE"
ORANGE = "#F59E0B"
GREEN = "#34D399"
RED = "#FB7185"
MUTED = "#94A3B8"
WHITE = "#F1F5F9"

PRIMARY = "A06_frozen"

NAMES = {
    "A06_frozen": "A06 Frozen",
    "exp003_baseline": "EXP003",
    "exp004": "EXP004",
    "buy_and_hold": "Buy & Hold",
    "passive_25": "Passive 25%",
    "passive_50": "Passive 50%",
    "passive_75": "Passive 75%",
    "development_exposure_matched": "Dev. Matched",
}

COLORS = {
    "A06_frozen": CYAN,
    "exp003_baseline": RED,
    "exp004": ORANGE,
    "buy_and_hold": WHITE,
    "passive_25": "#64748B",
    "passive_50": "#818CF8",
    "passive_75": "#A78BFA",
    "development_exposure_matched": GREEN,
}

NOTICE = (
    "EXP007 | Reserved historical holdout | "
    "Not prospective validation"
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sources():
    for manifest in [
        "docs/protocols/EXP007_protocol.sha256",
        "docs/protocols/EXP007_implementation.sha256",
    ]:
        subprocess.run(
            ["sha256sum", "-c", manifest],
            check=True,
        )

    for folder in [
        ROOT / "development",
        ROOT / "strategy",
        SOURCE,
    ]:
        subprocess.run(
            ["sha256sum", "-c", "SHA256SUMS.txt"],
            cwd=folder,
            check=True,
        )

    return {
        p.name: digest(p)
        for p in sorted(SOURCE.iterdir())
        if p.is_file()
    }


def figure(title, subtitle):
    return new_figure(
        title,
        f"{subtitle} | {NOTICE}",
        width=16,
        height=9,
    )


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError(
            "Dashboard output or staging already exists"
        )

    before = verify_sources()

    metrics = pd.read_csv(
        SOURCE / "portfolio_metrics.csv"
    ).set_index("strategy")

    predictive = pd.read_csv(
        SOURCE / "predictive_metrics.csv"
    ).set_index("model")

    daily = pd.read_csv(
        SOURCE / "daily_portfolios.csv",
        parse_dates=["Date"],
    )

    frame = pd.read_csv(
        SOURCE / "execution_frame.csv",
        parse_dates=["Date"],
    ).set_index("Date")

    predictions = pd.read_csv(
        SOURCE / "holdout_predictions.csv",
        parse_dates=["Date"],
    ).set_index("Date")

    paired = pd.read_csv(
        SOURCE / "paired_net_returns.csv",
        index_col=0,
        parse_dates=True,
    )

    tests = pd.read_csv(
        SOURCE / "primary_hypothesis_tests.csv"
    ).set_index("benchmark")

    metadata = json.loads(
        (SOURCE / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    assert paired.shape == (1146, 8)
    assert len(daily) == 9168
    assert len(predictions) == 1148
    assert predictions["target"].notna().sum() == 1127
    assert len(metrics) == 8
    assert len(predictive) == 4
    assert len(tests) == 7

    assert tests["valid_replications"].eq(50000).all()
    assert tests["invalid_replications"].eq(0).all()
    assert tests["superiority"].sum() == 1
    assert not metadata["primary_objective_achieved"]

    assert set(metrics.index) == set(NAMES)
    assert set(paired.columns) == set(NAMES)

    for name in NAMES:
        part = daily.loc[
            daily["strategy"].eq(name)
        ].set_index("Date")

        assert part.index.equals(paired.index)

        np.testing.assert_allclose(
            part["net_return"],
            paired[name],
            atol=1e-12,
        )

        np.testing.assert_allclose(
            part["equity"],
            100000 * (1 + paired[name]).cumprod(),
            rtol=1e-10,
        )

        np.testing.assert_allclose(
            part["equity"].iloc[-1],
            metrics.loc[name, "final_equity"],
            rtol=1e-10,
        )

    STAGING.mkdir()

    inventory = []

    def save(fig, number, name):
        filename = f"EXP007_{number:02d}_{name}.png"
        path = STAGING / filename

        save_chart(fig, path)

        inventory.append({
            "number": number,
            "filename": filename,
            "bytes": path.stat().st_size,
            "sha256": digest(path),
        })

        print(f"Chart {number:02d}/12: {filename}")

    def metric_bars(number, filename, title,
                    column, scale, unit):
        values = metrics[column].sort_values()

        fig = figure(
            title,
            "Eight frozen portfolio strategies",
        )

        ax = fig.add_subplot(111)

        bars = ax.barh(
            [NAMES[n] for n in values.index],
            values * scale,
            color=[COLORS[n] for n in values.index],
        )

        ax.bar_label(
            bars,
            fmt="%.3f" + unit,
            padding=5,
            color=WHITE,
        )

        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.margins(x=0.18)
        ax.set_xlabel(title)

        save(fig, number, filename)

    try:
        # 01 — Executive research summary

        a06 = metrics.loc[PRIMARY]

        fig = figure(
            "EXP007 | Executive Research Summary",
            "May 2022 - November 2026",
        )

        cards = [
            ("A06 CAGR", f"{a06['cagr']:.2%}", CYAN),
            ("A06 Sharpe", f"{a06['sharpe']:.3f}", CYAN),
            ("Maximum drawdown",
             f"{a06['max_drawdown']:.2%}", GREEN),
            ("LSTM ROC AUC",
             f"{predictive.loc['lstm', 'roc_auc']:.4f}",
             RED),
            ("Significant comparisons", "1 / 7", ORANGE),
            ("Primary objective", "NOT ACHIEVED", ORANGE),
        ]

        for i, (label, value, color) in enumerate(cards):
            ax = fig.add_subplot(2, 3, i + 1)

            ax.set_xticks([])
            ax.set_yticks([])

            ax.text(
                .5, .65, label,
                ha="center",
                transform=ax.transAxes,
                color=MUTED,
                fontsize=12,
            )

            ax.text(
                .5, .32, value,
                ha="center",
                transform=ax.transAxes,
                color=color,
                fontsize=22,
                fontweight="bold",
            )

        fig.subplots_adjust(
            wspace=.16, hspace=.30
        )

        save(fig, 1, "executive_summary")

        # 02 — Equity curves

        fig = figure(
            "Reserved Holdout Equity Curves",
            "Initial capital: USD 100,000 | Net of costs",
        )

        ax = fig.add_subplot(111)

        for name in NAMES:
            part = daily[daily["strategy"].eq(name)]

            ax.plot(
                part["Date"],
                part["equity"],
                label=NAMES[name],
                color=COLORS[name],
                linewidth=2.5 if name == PRIMARY else 1.2,
            )

        ax.set_ylabel("Portfolio equity (USD)")
        ax.legend(ncol=2, fontsize=9)

        save(fig, 2, "equity_curves")

        # 03 — Drawdowns

        fig = figure(
            "Portfolio Drawdown Comparison",
            "Daily drawdowns after transaction costs",
        )

        ax = fig.add_subplot(111)

        for name in NAMES:
            part = daily[daily["strategy"].eq(name)]

            ax.plot(
                part["Date"],
                100 * part["drawdown"],
                label=NAMES[name],
                color=COLORS[name],
                linewidth=2.3 if name == PRIMARY else 1,
            )

        ax.set_ylabel("Drawdown (%)")
        ax.legend(ncol=2, fontsize=9)

        save(fig, 3, "drawdowns")

        # 04 — Annualized return

        metric_bars(
            4, "annualized_return",
            "Annualized Net Return",
            "cagr", 100, "%",
        )

        # 05 — Sharpe ratio

        metric_bars(
            5, "sharpe_ratio",
            "Annualized Net Sharpe Ratio",
            "sharpe", 1, "",
        )

        # 06 — Risk-return map

        fig = figure(
            "Risk-Return Map",
            "Observed portfolios, not an efficient frontier",
        )

        ax = fig.add_subplot(111)

        for name, row in metrics.iterrows():
            ax.scatter(
                row["annual_volatility"] * 100,
                row["cagr"] * 100,
                color=COLORS[name],
                s=130 if name == PRIMARY else 65,
                label=NAMES[name],
            )

        ax.set_xlabel("Annualized volatility (%)")
        ax.set_ylabel("CAGR (%)")
        ax.legend(fontsize=9, loc="best")

        save(fig, 6, "risk_return_map")

        # 07 — Market exposure and regimes

        fig = figure(
            "Market Exposure and Trend Regimes",
            "Frozen A04 balanced allocation",
        )

        ax = fig.add_subplot(211)

        part = daily[
            daily["strategy"].eq(PRIMARY)
        ]

        ax.step(
            part["Date"],
            100 * part["position"],
            where="post",
            color=CYAN,
            linewidth=1.5,
        )

        ax.axhline(
            100 * metadata["development_matched_exposure"],
            color=GREEN,
            linestyle="--",
            label="Development matched exposure",
        )

        ax.set_ylabel("Allocation (%)")
        ax.set_ylim(-5, 105)
        ax.legend(fontsize=9)

        ax = fig.add_subplot(212)

        counts = frame["trend_regime"].value_counts(
            normalize=True
        ).reindex(
            ["bull", "sideways", "bear", "unknown"],
            fill_value=0,
        )

        bars = ax.bar(
            counts.index,
            100 * counts,
            color=[GREEN, ORANGE, RED, MUTED],
        )

        ax.bar_label(bars, fmt="%.1f%%", padding=4)
        ax.set_ylabel("Share of observations (%)")
        ax.set_ylim(0, max(counts.max() * 120, 10))

        fig.subplots_adjust(hspace=.40)

        save(fig, 7, "exposure_and_regimes")

        # 08 — Turnover and transaction costs

        fig = figure(
            "Turnover and Transaction Costs",
            "Commission: 5 bps | Slippage: 2 bps",
        )

        values = metrics["turnover"].sort_values()

        ax = fig.add_subplot(121)

        bars = ax.barh(
            [NAMES[n] for n in values.index],
            values,
            color=[COLORS[n] for n in values.index],
        )

        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_xlabel("Cumulative turnover")
        ax.margins(x=.20)

        ax = fig.add_subplot(122)

        bars = ax.barh(
            [NAMES[n] for n in values.index],
            values * 7,
            color=[COLORS[n] for n in values.index],
        )

        ax.bar_label(bars, fmt="%.1f", padding=3)
        ax.set_xlabel("Sum of proportional cost rates (bps)")
        ax.margins(x=.20)

        fig.subplots_adjust(wspace=.48)

        save(fig, 8, "turnover_and_costs")

        # 09 — Predictive model performance

        fig = figure(
            "Predictive Model Performance",
            "1,127 matured labels | 21-session horizon",
        )

        models = predictive.index.tolist()
        x = np.arange(len(models))

        ax = fig.add_subplot(121)

        for i, (column, label, color) in enumerate([
            ("accuracy", "Accuracy", CYAN),
            ("balanced_accuracy", "Balanced accuracy", GREEN),
            ("roc_auc", "ROC AUC", ORANGE),
        ]):
            ax.bar(
                x + (i - 1) * .24,
                predictive[column],
                width=.24,
                label=label,
                color=color,
            )

        ax.axhline(.5, color=MUTED, linestyle="--")
        ax.set_xticks(x, models)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)

        ax = fig.add_subplot(122)

        bars = ax.bar(
            models,
            predictive["brier_score"],
            color=CYAN,
        )

        ax.bar_label(bars, fmt="%.4f", padding=4)
        ax.set_ylabel("Brier score (lower is better)")
        ax.set_ylim(0, .42)

        fig.subplots_adjust(wspace=.30)

        save(fig, 9, "predictive_performance")

        # 10 — Calibration and probability distributions

        matured = predictions.dropna(subset=["target"])

        fig = figure(
            "Probability Calibration and Distribution",
            "Descriptive diagnostics | No recalibration",
        )

        ax = fig.add_subplot(121)

        ax.plot(
            [0, 1], [0, 1],
            color=MUTED,
            linestyle="--",
            label="Perfect calibration",
        )

        for model, color in [
            ("lstm", CYAN),
            ("logistic", ORANGE),
            ("historical", GREEN),
            ("majority", RED),
        ]:
            observed, predicted = calibration_curve(
                matured["target"],
                matured[model],
                n_bins=10,
                strategy="uniform",
            )

            ax.plot(
                predicted,
                observed,
                marker="o",
                color=color,
                label=model,
            )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed positive frequency")
        ax.legend(fontsize=8)

        ax = fig.add_subplot(122)

        bins = np.linspace(0, 1, 21)

        for model, color in [
            ("lstm", CYAN),
            ("logistic", ORANGE),
        ]:
            ax.hist(
                matured[model],
                bins=bins,
                alpha=.55,
                color=color,
                label=model,
            )

        ax.axvline(
            matured["historical"].iloc[0],
            color=GREEN,
            linestyle="--",
            label="Historical probability",
        )

        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observations")
        ax.legend(fontsize=8)

        fig.subplots_adjust(wspace=.30)

        save(fig, 10, "probability_calibration")

        # 11 — Bootstrap confidence intervals

        fig = figure(
            "Paired Bootstrap Confidence Intervals",
            "50,000 stationary trajectories | Mean block: 63",
        )

        ax = fig.add_subplot(111)

        ordered = tests.sort_values("observed")
        y = np.arange(len(ordered))

        for i, (name, row) in enumerate(
            ordered.iterrows()
        ):
            color = (
                GREEN if row["superiority"] else MUTED
            )

            ax.hlines(
                i,
                row["ci_lower"],
                row["ci_upper"],
                color=color,
                linewidth=2.5,
            )

            ax.scatter(
                row["observed"],
                i,
                color=color,
                s=65,
            )

        ax.axvline(
            0, color=WHITE, linestyle="--", linewidth=1
        )

        ax.set_yticks(
            y, [NAMES[n] for n in ordered.index]
        )

        ax.set_xlabel(
            "A06 minus benchmark Sharpe "
            "(marginal 95% interval)"
        )

        save(fig, 11, "bootstrap_intervals")

        # 12 — Primary hypothesis testing

        fig = figure(
            "Primary Hypothesis Testing",
            "Holm correction | Seven pre-specified comparisons",
        )

        ax = fig.add_subplot(111)

        ordered = tests.sort_values(
            "p_holm", ascending=False
        )

        bars = ax.barh(
            [NAMES[n] for n in ordered.index],
            ordered["p_holm"],
            color=[
                GREEN if v else MUTED
                for v in ordered["superiority"]
            ],
        )

        ax.bar_label(bars, fmt="%.5f", padding=4)

        ax.axvline(
            .05,
            color=ORANGE,
            linestyle="--",
            label="Significance threshold: 0.05",
        )

        ax.set_xlim(0, 1.18)
        ax.set_xlabel("Holm-adjusted p-value")
        ax.legend(fontsize=9, loc="lower right")

        save(fig, 12, "primary_hypotheses")

        # Final integrity and atomic publication

        assert len(inventory) == 12

        after = verify_sources()

        if before != after:
            raise RuntimeError("Source archive changed")

        dashboard_metadata = {
            "build": "014",
            "experiment": "EXP007",
            "charts": len(inventory),
            "holdout_recalculated": False,
            "bootstrap_rerun": False,
            "model_retrained": False,
            "strategy_reselected": False,
            "prospective_validation": False,
            "primary_objective_achieved": False,
            "source_sha256": before,
            "generator_sha256": digest(Path(__file__)),
            "shared_style_sha256": digest(
                Path("scripts/exp005_dashboard_style.py")
            ),
            "inventory": inventory,
        }

        (STAGING / "metadata.json").write_text(
            json.dumps(dashboard_metadata, indent=2),
            encoding="utf-8",
        )

        with (STAGING / "SHA256SUMS.txt").open(
            "x", encoding="utf-8", newline="\n"
        ) as manifest:
            for path in sorted(STAGING.iterdir()):
                if path.name != "SHA256SUMS.txt":
                    manifest.write(
                        f"{digest(path)}  {path.name}\n"
                    )

        STAGING.rename(OUTPUT)

    except Exception:
        plt.close("all")
        shutil.rmtree(STAGING, ignore_errors=True)
        raise

    print("===== DASHBOARD SUMMARY =====")
    print("Charts generated: 12")
    print("Source archive integrity: PASS")
    print("Holdout recalculated: NO")
    print("Bootstrap rerun: NO")
    print("STATUS: EXP007 DASHBOARD GENERATED")


if __name__ == "__main__":
    main()
