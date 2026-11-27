"""EXP006 frozen portfolio research dashboard."""

from pathlib import Path
import hashlib
import json
import tempfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import yaml

from PIL import Image

from exp005_dashboard_style import (
    new_figure,
    save_chart,
)

from run_portfolio_statistics_exp006 import (
    snapshots,
    verify_manifest,
)


ROOT = Path(
    "artifacts/portfolio_allocation/EXP006"
)

STAT = ROOT / "statistical_robustness"

CONFIG = Path(
    "configs/portfolio_dashboard_exp006.yaml"
)

PRIMARY = "A06_adaptive"

CHARTS = [
    "01_portfolio_equity_curves.png",
    "02_portfolio_drawdown_analysis.png",
    "03_dynamic_market_exposure.png",
    "04_risk_return_comparison.png",
    "05_allocation_family_performance.png",
    "06_walk_forward_strategy_selection.png",
    "07_turnover_transaction_costs.png",
    "08_fold_performance_stability.png",
    "09_bootstrap_confidence_intervals.png",
    "10_statistical_significance_holm.png",
    "11_leave_one_fold_out_stability.png",
    "12_executive_research_summary.png",
]

LABELS = {
    PRIMARY: "A06 Adaptive",
    "exp003_baseline": "EXP003",
    "exp004": "EXP004",
    "buy_and_hold": "Buy & Hold",
    "passive_25": "Passive 25%",
    "passive_50": "Passive 50%",
    "passive_75": "Passive 75%",
    "exposure_matched": "EXP004 Exposure Matched",
    "volatility_matched": "EXP004 Volatility Matched",
    "walk_forward_ex_ante": "EXP004 Ex Ante",
}

FOCUS = [
    PRIMARY,
    "exp003_baseline",
    "exp004",
    "buy_and_hold",
    "passive_50",
    "walk_forward_ex_ante",
]

METRICS = [
    "cagr_delta",
    "sharpe_delta",
    "mean_daily_log_return_delta",
]

METRIC_LABELS = [
    "CAGR difference (pp)",
    "Sharpe difference",
    "Daily mean log return (bps)",
]

SCALES = [100, 1, 10000]


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_inputs():

    data = {
        "daily": pd.read_csv(
            ROOT / "daily_portfolios.csv",
            parse_dates=["Date"],
        ),
        "metrics": pd.read_csv(
            ROOT / "portfolio_metrics.csv"
        ).set_index("strategy"),
        "selections": pd.read_csv(
            ROOT / "walk_forward_selections.csv",
            parse_dates=[
                "calibration_start",
                "calibration_end",
                "validation_start",
                "validation_end",
            ],
        ),
        "calibration": pd.read_csv(
            ROOT / "calibration_scores.csv"
        ),
        "returns": pd.read_csv(
            STAT / "paired_net_returns.csv",
            parse_dates=["Date"],
        ).set_index("Date"),
        "tests": pd.read_csv(
            STAT / "hypothesis_tests.csv"
        ),
        "primary": pd.read_csv(
            STAT / "primary_hypothesis_tests.csv"
        ),
        "folds": pd.read_csv(
            STAT / "fold_metrics.csv"
        ),
        "stability": pd.read_csv(
            STAT / "leave_one_fold_out.csv"
        ),
        "runtime": pd.read_csv(
            STAT / "runtime_summary.csv"
        ),
    }

    expected = {
        "daily": 177424,
        "metrics": 26,
        "selections": 4,
        "calibration": 84,
        "returns": 6824,
        "tests": 162,
        "primary": 27,
        "folds": 40,
        "stability": 108,
        "runtime": 6,
    }

    for name, count in expected.items():
        assert len(data[name]) == count, name

    daily = data["daily"]
    metrics = data["metrics"]
    returns = data["returns"]
    tests = data["tests"]

    assert returns.shape == (6824, 10)
    assert returns.index.is_unique
    assert returns.index.is_monotonic_increasing

    assert not daily.duplicated(
        ["strategy", "Date"]
    ).any()

    assert daily.groupby(
        "strategy"
    ).size().eq(6824).all()

    assert metrics.index.is_unique
    assert set(daily["strategy"]) == set(metrics.index)

    assert daily["position"].between(0, 1).all()
    assert daily["net_return"].gt(-1).all()
    assert daily["cost"].ge(0).all()
    assert daily["turnover"].ge(0).all()

    assert np.isfinite(
        returns.to_numpy(dtype=float)
    ).all()

    assert returns.gt(-1).all().all()

    for name, group in daily.groupby("strategy"):

        group = group.sort_values("Date")
        row = metrics.loc[name]

        assert pd.DatetimeIndex(
            group["Date"]
        ).equals(returns.index)

        r = group["net_return"].to_numpy()

        equity = (
            row["initial_capital"]
            * np.cumprod(1 + r)
        )

        np.testing.assert_allclose(
            equity,
            group["equity"],
            rtol=1e-10,
            atol=1e-7,
        )

        np.testing.assert_allclose(
            equity[-1],
            row["final_equity"],
            rtol=1e-10,
        )

        np.testing.assert_allclose(
            r.mean() / r.std(ddof=0)
            * np.sqrt(252),
            row["sharpe"],
            rtol=0,
            atol=1e-10,
        )

        np.testing.assert_allclose(
            np.expm1(
                252 * np.log1p(r).mean()
            ),
            row["cagr"],
            rtol=0,
            atol=1e-10,
        )

        if name in returns.columns:
            np.testing.assert_allclose(
                r,
                returns[name],
                rtol=0,
                atol=1e-12,
            )

    assert tests["testable"].all()
    assert tests["invalid_replications"].eq(0).all()

    assert tests.groupby(
        ["method", "block_size"]
    ).size().eq(27).all()

    rejected = tests.loc[tests["reject_null"]]

    assert len(rejected) == 12
    assert rejected["benchmark"].eq(
        "passive_25"
    ).all()

    assert set(rejected["metric"]) == {
        "cagr_delta",
        "mean_daily_log_return_delta",
    }

    assert rejected.groupby(
        ["method", "block_size"]
    ).size().eq(2).all()

    assert rejected["conclusion"].eq(
        "outperformance"
    ).all()

    assert data["runtime"][
        "replications"
    ].sum() == 300000

    assert data["calibration"].groupby(
        "validation_fold"
    ).size().eq(21).all()

    assert data["calibration"].groupby(
        "validation_fold"
    )["selected"].sum().eq(1).all()

    primary = data["primary"]

    pd.testing.assert_frame_equal(
        primary.reset_index(drop=True),
        tests.loc[
            tests["primary_configuration"]
        ].reset_index(drop=True),
    )

    sharpe = primary.loc[
        primary["metric"].eq("sharpe_delta")
    ]

    assert len(sharpe) == 9
    assert sharpe["observed"].gt(0).all()
    assert sharpe["ci_lower"].lt(0).all()
    assert sharpe["ci_upper"].gt(0).all()
    assert not sharpe["reject_null"].any()

    assert data["stability"][
        "sign_preserved"
    ].sum() == 95

    print("Dashboard numerical input checks: PASS")

    return data


def main():

    config = yaml.safe_load(
        CONFIG.read_text(encoding="utf-8")
    )

    theme = config["theme"]

    colors = {
        PRIMARY: theme["cyan"],
        "exp003_baseline": theme["muted"],
        "exp004": theme["orange"],
        "buy_and_hold": theme["white"],
        "passive_50": theme["green"],
        "walk_forward_ex_ante": theme["red"],
    }

    output = Path(
        config["artifacts"]["dashboard_directory"]
    )

    assert not output.exists()

    before = snapshots()

    statistical_hashes = verify_manifest(
        STAT / "SHA256SUMS.txt",
        STAT,
    )

    assert len(statistical_hashes) == 7

    config_hash = sha256(CONFIG)
    script_hash = sha256(Path(__file__))

    style_path = Path(
        "scripts/exp005_dashboard_style.py"
    )

    style_hash = sha256(style_path)

    d = load_inputs()

    m = d["metrics"]
    r = d["returns"]

    active = d["daily"].loc[
        d["daily"]["strategy"].eq(PRIMARY)
    ].sort_values("Date").set_index("Date")

    selections = d["selections"].sort_values(
        "validation_fold"
    )

    benchmarks = list(r.columns[1:])

    def figure(title, subtitle, width=16, height=9):

        return new_figure(
            title,
            subtitle,
            configuration=config,
            width=width,
            height=height,
        )

    def fold_lines(ax):

        for date in selections[
            "validation_start"
        ].iloc[1:]:

            ax.axvline(
                date,
                color=theme["muted"],
                linestyle="--",
                alpha=0.5,
                linewidth=0.8,
            )

    def legend(ax, **kwargs):

        ax.legend(
            fontsize=10,
            framealpha=0.9,
            **kwargs,
        )

    with tempfile.TemporaryDirectory(
        dir=output.parent
    ) as temporary:

        staging = Path(temporary) / "dashboard"
        staging.mkdir()

        inventory = []

        def save(fig, number):

            path = staging / CHARTS[number - 1]

            save_chart(
                fig,
                path,
                configuration=config,
            )

            with Image.open(path) as image:

                image.verify()

            with Image.open(path) as image:

                width, height = image.size
                dpi = image.info.get("dpi")

                assert image.format == "PNG"
                assert dpi is not None

                assert all(
                    abs(v - 300) < 0.1
                    for v in dpi
                )

                assert width >= 4800
                assert height >= 2700

            inventory.append({
                "number": number,
                "filename": path.name,
                "width": width,
                "height": height,
                "dpi": 300,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            })

            print(
                f"[{number:02d}/12] "
                f"{path.name} "
                f"({width} x {height})",
                flush=True,
            )

        # 01 - Portfolio equity curves

        fig = figure(
            "Portfolio Equity Curves",
            "Frozen net returns | USD 100,000 initial capital "
            "| 1995-2022 | Logarithmic scale",
        )

        ax = fig.add_subplot(111)

        equity = 100000 * (1 + r).cumprod()

        for name in FOCUS:

            ax.plot(
                equity.index,
                equity[name],
                label=LABELS[name],
                color=colors[name],
                linewidth=2.2 if name == PRIMARY else 1.2,
            )

        ax.set_yscale("log")
        ax.set_ylabel("Portfolio value (USD)")
        ax.yaxis.set_major_formatter(
            mticker.StrMethodFormatter("${x:,.0f}")
        )

        fold_lines(ax)
        legend(ax, loc="upper left", ncol=2)

        save(fig, 1)

        # 02 - Portfolio drawdowns

        fig = figure(
            "Portfolio Drawdown Analysis",
            "Peak-to-trough loss from frozen net equity "
            "| Initial capital included in running peak",
        )

        ax = fig.add_subplot(111)

        peaks = equity.cummax().clip(lower=100000)
        drawdowns = equity / peaks - 1

        for name in [
            PRIMARY,
            "exp004",
            "buy_and_hold",
            "passive_50",
        ]:

            ax.plot(
                drawdowns.index,
                drawdowns[name] * 100,
                color=colors[name],
                label=LABELS[name],
                linewidth=1.5,
            )

        ax.fill_between(
            drawdowns.index,
            drawdowns[PRIMARY] * 100,
            0,
            color=theme["cyan"],
            alpha=0.12,
        )

        ax.set_ylabel("Drawdown (%)")
        fold_lines(ax)
        legend(ax, loc="lower left", ncol=2)

        save(fig, 2)

        # 03 - Dynamic exposure

        fig = figure(
            "Dynamic Market Exposure",
            "A06 adaptive allocation | Daily exposure "
            "and archived market regimes",
        )

        axes = fig.subplots(
            2, 1,
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1]},
        )

        axes[0].plot(
            active.index,
            active["position"] * 100,
            color=theme["cyan"],
            linewidth=0.7,
            alpha=0.55,
            label="Daily exposure",
        )

        axes[0].plot(
            active.index,
            active["position"].rolling(63).mean() * 100,
            color=theme["orange"],
            linewidth=1.7,
            label="63-session trailing mean",
        )

        axes[0].axhline(
            active["position"].mean() * 100,
            color=theme["white"],
            linestyle="--",
            label="Full-period descriptive mean",
        )

        axes[0].set_ylim(-3, 105)
        axes[0].set_ylabel("Market exposure (%)")

        legend(axes[0], loc="lower left", ncol=3)

        regime_colors = {
            "bull": theme["green"],
            "sideways": theme["orange"],
            "bear": theme["red"],
        }

        for regime, color in regime_colors.items():

            mask = active["trend_regime"].eq(regime)

            axes[1].fill_between(
                active.index,
                0,
                1,
                where=mask.to_numpy(),
                color=color,
                step="post",
                label=regime.title(),
            )

        axes[1].set_yticks([])
        axes[1].set_ylabel("Trend")
        legend(axes[1], loc="upper left", ncol=3)

        for ax in axes:
            fold_lines(ax)

        save(fig, 3)

        # 04 - Risk-return comparison

        fig = figure(
            "Risk-Return Comparison",
            "26 archived portfolios | Fixed candidates are "
            "descriptive, not retrospectively selected",
        )

        ax = fig.add_subplot(111)

        candidates = m.loc[
            m["role"].eq("descriptive_candidate")
        ]

        family_colors = {
            "A01": theme["muted"],
            "A02": theme["red"],
            "A03": theme["orange"],
            "A04": theme["green"],
            "A05": "#A78BFA",
        }

        for family, color in family_colors.items():

            group = candidates.loc[
                candidates.index.str.startswith(family)
            ]

            ax.scatter(
                group["annual_volatility"] * 100,
                group["cagr"] * 100,
                color=color,
                s=65,
                alpha=0.85,
                label=family,
            )

        passive = m.loc[
            m["role"].eq("benchmark")
        ]

        ax.scatter(
            passive["annual_volatility"] * 100,
            passive["cagr"] * 100,
            marker="s",
            color=theme["white"],
            s=65,
            label="Passive benchmarks",
        )

        a = m.loc[PRIMARY]

        ax.scatter(
            a["annual_volatility"] * 100,
            a["cagr"] * 100,
            color=theme["cyan"],
            marker="*",
            s=330,
            label="A06 Adaptive",
            zorder=5,
        )

        ax.annotate(
            "A06 Adaptive",
            (
                a["annual_volatility"] * 100,
                a["cagr"] * 100,
            ),
            xytext=(12, -20),
            textcoords="offset points",
            color=theme["cyan"],
        )

        ax.set_xlabel("Annualized volatility (%)")
        ax.set_ylabel("Net CAGR (%)")
        legend(ax, loc="upper left", ncol=2)

        save(fig, 4)

        # 05 - Allocation family performance

        fig = figure(
            "Allocation Family Performance",
            "All 21 fixed candidates and A06 | "
            "Full-period descriptive Sharpe ratios",
            width=16,
            height=11,
        )

        ax = fig.add_subplot(111)

        group = pd.concat([
            candidates,
            m.loc[[PRIMARY]],
        ]).iloc[::-1]

        bar_colors = [
            theme["cyan"]
            if name == PRIMARY
            else family_colors[name[:3]]
            for name in group.index
        ]

        ax.barh(
            group.index,
            group["sharpe"],
            color=bar_colors,
            alpha=0.9,
        )

        ax.axvline(
            m.loc[PRIMARY, "sharpe"],
            color=theme["cyan"],
            linestyle="--",
            linewidth=1,
        )

        for i, value in enumerate(group["sharpe"]):

            ax.text(
                value + 0.008,
                i,
                f"{value:.3f}",
                va="center",
                fontsize=9,
            )

        ax.set_xlim(
            0,
            group["sharpe"].max() + 0.10,
        )

        ax.set_xlabel("Net Sharpe ratio")

        fig.subplots_adjust(left=0.20)

        save(fig, 5)

        # 06 - Walk-forward selection

        fig = figure(
            "Walk-Forward Strategy Selection",
            "Expanding calibration | 21 candidates per fold "
            "| Two excluded returns before validation",
            width=16,
            height=11,
        )

        axes = fig.subplots(
            2, 1,
            gridspec_kw={"height_ratios": [1, 3]},
        )

        ax = axes[0]

        ax.bar(
            selections["validation_fold"].astype(str),
            selections["calibration_observations"],
            color=theme["cyan"],
            alpha=0.8,
        )

        for i, row in enumerate(
            selections.itertuples()
        ):

            ax.text(
                i,
                row.calibration_observations + 100,
                f"{row.calibration_observations:,}",
                ha="center",
                fontsize=10,
            )

        ax.set_ylim(
            0,
            selections[
                "calibration_observations"
            ].max() * 1.2,
        )

        ax.set_ylabel("Calibration observations")
        ax.set_xlabel("Validation fold")

        calibration = d["calibration"]

        scores = calibration.pivot(
            index="candidate_id",
            columns="validation_fold",
            values="sharpe",
        )

        ax = axes[1]

        image = ax.imshow(
            scores.to_numpy(dtype=float),
            aspect="auto",
            cmap="viridis",
        )

        ax.set_xticks(
            range(len(scores.columns)),
            [f"Fold {f}" for f in scores.columns],
        )

        ax.set_yticks(
            range(len(scores.index)),
            scores.index,
            fontsize=9,
        )

        for row in selections.itertuples():

            x = scores.columns.get_loc(
                row.validation_fold
            )

            y = scores.index.get_loc(
                row.selected_candidate_id
            )

            ax.scatter(
                x,
                y,
                marker="s",
                facecolors="none",
                edgecolors=theme["white"],
                s=210,
                linewidths=2,
            )

        fig.colorbar(
            image,
            ax=ax,
            label="Calibration net Sharpe",
            fraction=0.025,
            pad=0.02,
        )

        ax.set_title(
            "Calibration scores | White outline = selected"
        )

        fig.subplots_adjust(
            left=0.19,
            hspace=0.45,
        )

        save(fig, 6)

        # 07 - Turnover and transaction costs

        fig = figure(
            "Turnover & Transaction Costs",
            "Archived daily turnover and cost fractions "
            "| 5 bps commission + 2 bps slippage",
        )

        names = [
            PRIMARY,
            "A01_s1",
            "A03_v0.10",
            "A04_conservative",
            "A04_balanced",
            "passive_25",
            "passive_50",
            "passive_75",
            "buy_and_hold",
        ]

        cost_table = d["daily"].groupby(
            "strategy"
        ).agg(
            turnover=("turnover", "sum"),
            cost=("cost", "sum"),
        ).loc[names]

        axes = fig.subplots(1, 2)

        bar_colors = [
            theme["cyan"]
            if name == PRIMARY
            else theme["muted"]
            for name in names
        ]

        labels = [
            LABELS.get(name, name)
            for name in names
        ]

        axes[0].barh(
            labels,
            cost_table["turnover"],
            color=bar_colors,
        )

        axes[0].set_xlabel(
            "Cumulative traded notional / equity"
        )

        axes[0].set_title("Recorded daily turnover")

        axes[1].barh(
            labels,
            cost_table["cost"] * 100,
            color=bar_colors,
        )

        axes[1].set_xlabel(
            "Sum of daily cost fractions (%)"
        )

        axes[1].set_title(
            "Recorded daily cost fractions"
        )

        for ax in axes:
            ax.invert_yaxis()

        fig.subplots_adjust(
            left=0.17,
            wspace=0.60,
        )

        save(fig, 7)

        # 08 - Fold performance

        fig = figure(
            "Fold Performance & Stability",
            "Four historical validation folds "
            "| Descriptive statistics only",
        )

        axes = fig.subplots(2, 1)

        for name in FOCUS:

            group = d["folds"].loc[
                d["folds"]["strategy"].eq(name)
            ].sort_values("fold")

            for ax, metric, scale in [
                (axes[0], "sharpe", 1),
                (
                    axes[1],
                    "annualized_geometric_return",
                    100,
                ),
            ]:

                ax.plot(
                    group["fold"],
                    group[metric] * scale,
                    color=colors[name],
                    label=LABELS[name],
                    marker="o",
                    linewidth=2.5
                    if name == PRIMARY
                    else 1.2,
                )

        axes[0].set_ylabel("Sharpe ratio")
        axes[1].set_ylabel("Annualized return (%)")

        for ax in axes:

            ax.set_xticks([2, 3, 4, 5])
            ax.axhline(
                0,
                color=theme["muted"],
                linewidth=0.7,
            )

        legend(
            axes[0],
            loc="upper center",
            ncol=3,
            bbox_to_anchor=(0.5, 1.25),
        )

        axes[1].set_xlabel("Validation fold")

        fig.subplots_adjust(
            top=0.76,
            hspace=0.35,
        )

        save(fig, 8)

        # 09 - Bootstrap confidence intervals

        fig = figure(
            "Bootstrap Confidence Intervals",
            "Stationary 63 | 50,000 replications "
            "| Marginal percentile intervals at 95%",
            width=18,
            height=10,
        )

        axes = fig.subplots(1, 3)

        for ax, metric, title, scale in zip(
            axes,
            METRICS,
            METRIC_LABELS,
            SCALES,
        ):

            group = d["primary"].loc[
                d["primary"]["metric"].eq(metric)
            ].set_index("benchmark").loc[benchmarks]

            for i, row in enumerate(
                group.itertuples()
            ):

                color = (
                    theme["green"]
                    if row.reject_null
                    else theme["cyan"]
                )

                ax.hlines(
                    i,
                    row.ci_lower * scale,
                    row.ci_upper * scale,
                    color=color,
                    linewidth=2,
                )

                ax.scatter(
                    row.observed * scale,
                    i,
                    color=color,
                    s=35,
                    zorder=3,
                )

            ax.axvline(
                0,
                color=theme["muted"],
                linestyle="--",
            )

            ax.set_yticks(
                range(len(benchmarks)),
                [LABELS[n] for n in benchmarks]
                if ax is axes[0]
                else [],
            )

            ax.invert_yaxis()
            ax.set_title(title)

        fig.subplots_adjust(
            left=0.22,
            wspace=0.25,
        )

        fig.text(
            0.5,
            0.08,
            "Green: Holm rejection | Cyan: inconclusive "
            "| Intervals are not multiplicity-adjusted",
            ha="center",
            color=theme["muted"],
            fontsize=10,
        )

        save(fig, 9)

        # 10 - Statistical significance

        fig = figure(
            "Statistical Significance & Holm Correction",
            "27 hypotheses per configuration "
            "| Same two return hypotheses rejected in all six",
        )

        axes = fig.subplots(1, 2)

        tests = d["tests"]

        counts = tests.groupby(
            ["method", "block_size"]
        )["reject_null"].sum()

        labels = [
            f"{method[0].upper()}{block}"
            for method, block in counts.index
        ]

        x = np.arange(len(counts))

        axes[0].bar(
            x,
            counts,
            color=theme["green"],
            label="Rejected",
        )

        axes[0].bar(
            x,
            27 - counts,
            bottom=counts,
            color=theme["muted"],
            alpha=0.5,
            label="Inconclusive",
        )

        axes[0].set_xticks(x, labels)
        axes[0].set_ylabel("Hypotheses")
        axes[0].set_title("162 statistical evaluations")
        legend(axes[0], loc="upper right")

        for metric, color, label in [
            (
                "cagr_delta",
                theme["cyan"],
                "CAGR",
            ),
            (
                "mean_daily_log_return_delta",
                theme["orange"],
                "Mean log return",
            ),
        ]:

            group = tests.loc[
                tests["benchmark"].eq("passive_25")
                & tests["metric"].eq(metric)
            ].set_index(
                ["method", "block_size"]
            ).loc[counts.index]

            axes[1].plot(
                x,
                group["p_value_holm"],
                marker="o",
                color=color,
                linewidth=2,
                label=label,
            )

        axes[1].axhline(
            0.05,
            color=theme["red"],
            linestyle="--",
            label="5% threshold",
        )

        axes[1].set_xticks(x, labels)
        axes[1].set_ylim(0, 0.06)
        axes[1].set_ylabel("Holm-adjusted p-value")
        axes[1].set_title("A06 vs Passive 25%")
        legend(axes[1], loc="upper right")

        fig.subplots_adjust(wspace=0.28)

        save(fig, 10)

        # 11 - Leave-one-fold-out

        fig = figure(
            "Leave-One-Fold-Out Stability",
            "108 descriptive comparisons | Green = sign preserved "
            "| Red = sign changed",
            width=18,
            height=10,
        )

        axes = fig.subplots(1, 3)

        stability = d["stability"]

        from matplotlib.colors import ListedColormap

        cmap = ListedColormap([
            theme["red"],
            theme["green"],
        ])

        for ax, metric, title in zip(
            axes,
            METRICS,
            METRIC_LABELS,
        ):

            group = stability.loc[
                stability["metric"].eq(metric)
            ]

            matrix = group.pivot(
                index="benchmark",
                columns="excluded_fold",
                values="sign_preserved",
            ).loc[benchmarks]

            ax.imshow(
                matrix.to_numpy(dtype=int),
                cmap=cmap,
                vmin=0,
                vmax=1,
                aspect="auto",
            )

            ax.grid(False)

            ax.set_xticks(
                range(4),
                [f"-F{f}" for f in matrix.columns],
            )

            ax.set_yticks(
                range(len(benchmarks)),
                [LABELS[n] for n in benchmarks]
                if ax is axes[0]
                else [],
            )

            preserved = int(
                matrix.to_numpy().sum()
            )

            ax.set_title(
                f"{title}\n"
                f"{preserved}/36 signs preserved"
            )

            for y in range(len(benchmarks)):
                for x in range(4):

                    ax.text(
                        x,
                        y,
                        "Same"
                        if matrix.iloc[y, x]
                        else "Changed",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color=theme["navy"],
                        fontweight="bold",
                    )

        fig.subplots_adjust(
            left=0.22,
            wspace=0.15,
        )

        save(fig, 11)

        # 12 - Executive summary

        fig = figure(
            "EXP006 | Executive Research Summary",
            "BUILD 013 - Walk-Forward Portfolio Allocation "
            "| Exploratory historical research",
            width=18,
            height=11,
        )

        a = m.loc[PRIMARY]

        kpis = [
            ("NET CAGR", f"{a.cagr:.2%}"),
            ("NET SHARPE", f"{a.sharpe:.4f}"),
            ("MAX DRAWDOWN", f"{a.max_drawdown:.2%}"),
            ("FINAL EQUITY", f"${a.final_equity:,.0f}"),
        ]

        for i, (label, value) in enumerate(kpis):

            x = 0.08 + i * 0.23

            fig.text(
                x,
                0.83,
                label,
                fontsize=11,
                color=theme["muted"],
            )

            fig.text(
                x,
                0.775,
                value,
                fontsize=25,
                fontweight="bold",
                color=theme["cyan"],
            )

        axes = fig.subplots(2, 2)

        ax = axes[0, 0]

        names = [
            PRIMARY,
            "A04_balanced",
            "A04_conservative",
            "buy_and_hold",
            "passive_50",
        ]

        group = m.loc[names]

        ax.barh(
            [LABELS.get(n, n) for n in names],
            group["sharpe"],
            color=[
                theme["cyan"]
                if n == PRIMARY
                else theme["muted"]
                for n in names
            ],
        )

        ax.invert_yaxis()
        ax.set_title("Historical Sharpe comparison")
        ax.set_xlabel("Sharpe ratio")

        ax = axes[0, 1]

        ax.bar(
            ["Probability", "Regime-aware"],
            [1, 3],
            color=[
                theme["orange"],
                theme["green"],
            ],
        )

        ax.set_ylim(0, 4)
        ax.set_ylabel("Selected folds")
        ax.set_title("Walk-forward selection families")

        ax = axes[1, 0]

        ax.axis("off")

        lines = [
            "STATISTICAL ROBUSTNESS",
            "",
            "300,000 bootstrap trajectories",
            "162 evaluations across six configurations",
            "12 rejections: same two return hypotheses",
            "150 inconclusive evaluations",
            "0 significant Sharpe improvements",
            "95/108 leave-one-fold-out signs preserved",
        ]

        ax.text(
            0.02,
            0.95,
            "\n".join(lines),
            va="top",
            fontsize=12,
            linespacing=1.6,
            color=theme["white"],
        )

        ax = axes[1, 1]

        ax.axis("off")

        lines = [
            "SCIENTIFIC CONCLUSION",
            "",
            "Historical risk-adjusted improvement.",
            "Return advantage versus Passive 25%.",
            "No demonstrated alpha or LSTM-specific edge.",
            "Fixed candidates remain descriptive.",
            "",
            "BUILD 014: Independent Final Holdout",
            "Holdout remains untouched.",
        ]

        ax.text(
            0.02,
            0.95,
            "\n".join(lines),
            va="top",
            fontsize=12,
            linespacing=1.6,
            color=theme["white"],
        )

        fig.subplots_adjust(
            left=0.16,
            right=0.96,
            top=0.69,
            bottom=0.12,
            hspace=0.45,
            wspace=0.40,
        )

        save(fig, 12)

        # Final archive and integrity gate

        assert len(inventory) == 12

        assert [
            row["filename"]
            for row in inventory
        ] == CHARTS

        assert snapshots() == before

        assert verify_manifest(
            STAT / "SHA256SUMS.txt",
            STAT,
        ) == statistical_hashes

        assert sha256(CONFIG) == config_hash
        assert sha256(Path(__file__)) == script_hash
        assert sha256(style_path) == style_hash

        metadata = {
            "build": "013",
            "experiment": "EXP006",
            "charts": 12,
            "research": config["research"],
            "configuration_sha256": config_hash,
            "generator_sha256": script_hash,
            "shared_style_sha256": style_hash,
            "input_sha256": before,
            "statistical_archive_sha256": statistical_hashes,
            "inventory": inventory,
        }

        (staging / "metadata.json").write_text(
            json.dumps(
                metadata,
                indent=2,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        manifest = staging / "SHA256SUMS.txt"

        manifest.write_text(
            "".join(
                f"{sha256(path)}  {path.name}\n"
                for path in sorted(staging.iterdir())
            ),
            encoding="utf-8",
            newline="\n",
        )

        assert len(
            verify_manifest(manifest, staging)
        ) == 13

        staging.rename(output)

    print("\n===== DASHBOARD INVENTORY =====")

    print(
        pd.DataFrame(inventory).to_string(index=False)
    )

    print("\n===== FINAL VALIDATION =====")
    print("Dashboard charts: 12 / 12")
    print("Numerical input integrity: PASS")
    print("Frozen historical sources: PASS")
    print("Economic archive integrity: PASS")
    print("Statistical archive integrity: PASS")
    print("PNG resolution and DPI: PASS")
    print("Dashboard SHA256 integrity: PASS")
    print("Bootstrap reexecution: NO")
    print("Strategy recalculation: NO")
    print("Final holdout used: NO")
    print("STATUS: EXP006 DASHBOARD GENERATED")


if __name__ == "__main__":
    main()
