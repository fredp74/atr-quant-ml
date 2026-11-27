"""ATR Quant ML - EXP004 research visualization."""

import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import PercentFormatter


OPT = Path("artifacts/signal_optimization/EXP004")
BENCH = Path("artifacts/signal_benchmarks/EXP004")
STAT = Path(
    "artifacts/signal_statistical_robustness/EXP004/full"
)

OUTPUT = Path("artifacts/signal_dashboard/EXP004")

NAVY = "#0B1729"
PANEL = "#13243A"
CYAN = "#22D3EE"
ORANGE = "#F59E0B"
WHITE = "#F1F5F9"
MUTED = "#94A3B8"
GREEN = "#34D399"
RED = "#FB7185"
GRID = "#30445C"

NAMES = {
    "exp004": "EXP004 Optimized",
    "exp003_baseline": "EXP003 Baseline",
    "buy_and_hold": "Buy & Hold SPY",
    "passive_25": "Passive 25%",
    "passive_50": "Passive 50%",
    "passive_75": "Passive 75%",
    "exposure_matched": "Exposure Matched Ex Post",
    "volatility_matched": "Volatility Matched Ex Post",
    "walk_forward_ex_ante": "Walk-Forward Exposure Ex Ante",
}

SHORT = {
    "EXP004 Optimized": "EXP004",
    "EXP003 Baseline": "EXP003",
    "Buy & Hold SPY": "Buy & Hold",
    "Passive 25%": "Passive 25%",
    "Passive 50%": "Passive 50%",
    "Passive 75%": "Passive 75%",
    "Exposure Matched Ex Post": "Exposure Matched",
    "Volatility Matched Ex Post": "Volatility Matched",
    "Walk-Forward Exposure Ex Ante": "Walk-Forward Ex Ante",
}

COLORS = {
    "exp004": CYAN,
    "exp003_baseline": ORANGE,
    "buy_and_hold": WHITE,
    "passive_25": "#64748B",
    "passive_50": "#818CF8",
    "passive_75": "#C084FC",
    "exposure_matched": GREEN,
    "volatility_matched": RED,
    "walk_forward_ex_ante": "#FDE047",
}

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
    "grid.alpha": 0.45,
    "axes.grid": True,
    "axes.axisbelow": True,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "legend.facecolor": PANEL,
    "legend.edgecolor": GRID,
    "legend.labelcolor": WHITE,
})


def verify(root):

    manifest = root / "SHA256SUMS.txt"

    for line in manifest.read_text(
        encoding="utf-8"
    ).splitlines():

        digest, filename = line.split(maxsplit=1)

        actual = hashlib.sha256(
            (root / filename.strip()).read_bytes()
        ).hexdigest()

        if actual != digest:
            raise ValueError(
                f"Integrity failure: {filename}"
            )


def figure(title, subtitle="", figsize=(14, 8)):

    fig, ax = plt.subplots(figsize=figsize)

    fig.suptitle(
        title,
        fontsize=23,
        fontweight="bold",
        x=0.07,
        y=0.96,
        ha="left",
    )

    fig.text(
        0.07, 0.905,
        subtitle,
        color=MUTED,
        fontsize=11,
    )

    return fig, ax


def save(fig, filename):

    fig.text(
        0.07, 0.025,
        "ATR QUANT ML  |  BUILD 011  |  EXP004",
        fontsize=9,
        color=MUTED,
    )

    fig.text(
        0.93, 0.025,
        "Algotradingresearch.com",
        fontsize=10,
        color=CYAN,
        ha="right",
    )

    fig.tight_layout(
        rect=(0.04, 0.06, 0.97, 0.88)
    )

    fig.savefig(
        OUTPUT / filename,
        dpi=300,
        facecolor=NAVY,
    )

    plt.close(fig)

    print(f"CREATED: {filename}")


def color_for(name):

    for key, value in NAMES.items():

        if value == name:
            return COLORS[key]

    return MUTED


def bar_chart(summary, metric, title,
              filename, percentage=False):

    data = summary.sort_values(metric)

    fig, ax = figure(
        title,
        "Net of transaction costs | 1995-2022",
    )

    values = data[metric].to_numpy()

    bars = ax.barh(
        data["strategy"].map(SHORT),
        values,
        color=[
            color_for(name)
            for name in data["strategy"]
        ],
    )

    labels = [
        f"{v:.2%}" if percentage
        else f"{v:.4f}"
        for v in values
    ]

    ax.bar_label(
        bars,
        labels=labels,
        padding=6,
        color=WHITE,
    )

    ax.margins(x=0.18)

    if percentage:
        ax.xaxis.set_major_formatter(
            PercentFormatter(1)
        )

    save(fig, filename)


def forest(reference, metric, title, filename):

    data = reference.loc[
        reference["metric"].eq(metric)
    ].copy()

    data = data.sort_values("observed")

    assert len(data) == 8

    scale = 100 if metric == "cagr_difference" else 1

    observed = data["observed"].to_numpy() * scale
    lower = data["ci_lower"].to_numpy() * scale
    upper = data["ci_upper"].to_numpy() * scale

    labels = [
        SHORT[NAMES[key]]
        for key in data["benchmark"]
    ]

    fig, ax = figure(
        title,
        "Stationary bootstrap | Block 63 | "
        "10,000 replications | Marginal 95% CI",
    )

    y = np.arange(len(data))

    ax.axvline(
        0, color=WHITE,
        linestyle="--",
        linewidth=1,
    )

    for i in range(len(data)):

        color = (
            GREEN if observed[i] > 0 else RED
        )

        ax.hlines(
            y[i],
            lower[i],
            upper[i],
            color=color,
            linewidth=2.5,
        )

        ax.scatter(
            observed[i],
            y[i],
            color=color,
            s=65,
            zorder=3,
        )

    ax.set_yticks(y, labels)

    ax.set_xlabel(
        "CAGR difference (percentage points)"
        if metric == "cagr_difference"
        else "Sharpe ratio difference"
    )

    ax.set_title(
        "All Holm-adjusted hypotheses inconclusive",
        color=MUTED,
        fontsize=11,
    )

    save(fig, filename)


def main():

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    for root in [OPT, BENCH, STAT]:
        verify(root)

    summary = pd.read_csv(
        BENCH / "performance_summary.csv"
    )

    selections = pd.read_csv(
        OPT / "selected_policies.csv"
    )

    reference = pd.read_csv(
        STAT / "reference_configuration.csv"
    )

    tests = pd.read_csv(
        STAT / "hypothesis_tests.csv"
    )

    allocations = pd.read_csv(
        BENCH / "ex_ante_allocations.csv",
        parse_dates=["Date"],
    ).set_index("Date")

    frames = {
        key: pd.read_csv(
            BENCH / f"{key}_daily.csv",
            parse_dates=["Date"],
        ).set_index("Date")
        for key in NAMES
    }

    assert len(summary) == 9
    assert len(selections) == 4
    assert len(reference) == 40
    assert len(tests) == 144
    assert tests["conclusion"].eq(
        "inconclusive"
    ).all()

    assert set(summary["strategy"]) == set(
        NAMES.values()
    )

    dates = frames["exp004"].index

    for frame in frames.values():

        assert len(frame) == 6824
        assert frame.index.equals(dates)

    assert allocations.index.equals(dates)

    OUTPUT.mkdir(parents=True)

    # 01 - Executive dashboard

    fig, axes = plt.subplots(
        2, 2, figsize=(18, 12)
    )

    fig.suptitle(
        "EXP004 | Executive Research Dashboard",
        fontsize=25,
        fontweight="bold",
    )

    for key in [
        "exp004",
        "exp003_baseline",
        "exposure_matched",
        "volatility_matched",
        "walk_forward_ex_ante",
    ]:

        axes[0, 0].plot(
            frames[key]["equity"],
            color=COLORS[key],
            label=SHORT[NAMES[key]],
            linewidth=1.6,
        )

    axes[0, 0].set_title("Portfolio Equity")
    axes[0, 0].legend(fontsize=8)

    axes[0, 0].set_yscale("log")

    for key in [
        "exp004",
        "exp003_baseline",
        "volatility_matched",
    ]:

        axes[0, 1].plot(
            frames[key]["drawdown"],
            color=COLORS[key],
            label=SHORT[NAMES[key]],
        )

    axes[0, 1].set_title("Drawdown")
    axes[0, 1].yaxis.set_major_formatter(
        PercentFormatter(1)
    )
    axes[0, 1].legend(fontsize=8)

    ordered = summary.sort_values("sharpe")

    axes[1, 0].barh(
        ordered["strategy"].map(SHORT),
        ordered["sharpe"],
        color=[
            color_for(name)
            for name in ordered["strategy"]
        ],
    )

    axes[1, 0].set_title("Risk-Adjusted Performance")

    axes[1, 1].axis("off")

    metrics = summary.set_index("strategy")

    exp4 = metrics.loc["EXP004 Optimized"]
    exp3 = metrics.loc["EXP003 Baseline"]

    reduction = (
        1 - exp4["turnover"] / exp3["turnover"]
    )

    lines = [
        ("CAGR", f"{exp4['cagr']:.2%}"),
        ("Sharpe", f"{exp4['sharpe']:.4f}"),
        ("Max drawdown", f"{exp4['max_drawdown']:.2%}"),
        ("Turnover reduction", f"{reduction:.2%}"),
        ("Bootstrap replications", "480,000"),
        ("Significant hypotheses", "0 / 144"),
        ("Final holdout", "UNTOUCHED"),
    ]

    for i, (label, value) in enumerate(lines):

        y = 0.92 - i * 0.125

        axes[1, 1].text(
            0.02, y, label,
            color=MUTED,
            fontsize=12,
            transform=axes[1, 1].transAxes,
        )

        axes[1, 1].text(
            0.98, y, value,
            color=CYAN,
            fontsize=15,
            fontweight="bold",
            ha="right",
            transform=axes[1, 1].transAxes,
        )

    save(fig, "01_research_dashboard.png")

    # 02 - Equity curves

    fig, ax = figure(
        "Portfolio Equity Comparison",
        "Initial capital $100,000 | Logarithmic scale",
    )

    for key, frame in frames.items():

        ax.plot(
            frame["equity"],
            label=SHORT[NAMES[key]],
            color=COLORS[key],
            linewidth=2.2 if key == "exp004" else 1.2,
        )

    ax.set_yscale("log")
    ax.set_ylabel("Portfolio value (USD)")
    ax.legend(ncol=3, fontsize=9)

    save(fig, "02_equity_curves.png")

    # 03 - Drawdown

    fig, ax = figure(
        "Historical Drawdown Comparison",
        "Continuous execution | Net returns",
    )

    for key, frame in frames.items():

        ax.plot(
            frame["drawdown"],
            color=COLORS[key],
            label=SHORT[NAMES[key]],
            linewidth=2 if key == "exp004" else 0.9,
            alpha=1 if key == "exp004" else 0.75,
        )

    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )

    ax.legend(ncol=3, fontsize=9)

    save(fig, "03_drawdown_comparison.png")

    # 04 and 05 - Performance rankings

    bar_chart(
        summary,
        "cagr",
        "Annualized Return Comparison",
        "04_annualized_returns.png",
        percentage=True,
    )

    bar_chart(
        summary,
        "sharpe",
        "Sharpe Ratio Comparison",
        "05_sharpe_comparison.png",
    )

    # 06 - Turnover and exposure

    fig, axes = plt.subplots(
        1, 2, figsize=(18, 8)
    )

    fig.suptitle(
        "Trading Activity & Market Exposure",
        fontsize=23,
        fontweight="bold",
    )

    data = summary.sort_values("turnover")

    for ax, metric, title in [
        (axes[0], "turnover", "Cumulative Turnover"),
        (axes[1], "market_exposure", "Mean Market Exposure"),
    ]:

        ax.barh(
            data["strategy"].map(SHORT),
            data[metric],
            color=[
                color_for(name)
                for name in data["strategy"]
            ],
        )

        ax.set_title(title)

    axes[1].xaxis.set_major_formatter(
        PercentFormatter(1)
    )

    save(fig, "06_turnover_exposure.png")

    # 07 - Policy stability

    fig, ax = figure(
        "Walk-Forward Policy Selection",
        "384 candidates per calibration window",
    )

    folds = selections["validation_fold"].astype(str)

    bars = ax.bar(
        folds,
        selections["eligible_count"],
        color=CYAN,
        width=0.5,
    )

    for bar, (_, row) in zip(
        bars, selections.iterrows()
    ):

        label = (
            f"Candidate {int(row['selected_candidate_id'])}"
            f"\nEntry: {row['entry_threshold']:.2f}"
            f"\nConfirmation: "
            f"{int(row['entry_confirmation'])}/"
            f"{int(row['exit_confirmation'])}"
            f"\nHolding: {int(row['min_holding_period'])}"
        )

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            label,
            ha="center",
            fontsize=10,
        )

    ax.set_ylim(
        0, selections["eligible_count"].max() + 7
    )

    ax.set_xlabel("Validation fold")
    ax.set_ylabel("Eligible candidates")

    save(fig, "07_policy_stability.png")

    # 08 - Ex-ante allocation

    fig, ax = figure(
        "Walk-Forward Ex-Ante Allocation",
        "Weights estimated from calibration data only",
    )

    weights = allocations["allocation"]

    ax.stackplot(
        weights.index,
        weights,
        1 - weights,
        labels=["SPY", "Cash"],
        colors=[CYAN, GRID],
        step="post",
    )

    ax.set_ylim(0, 1)

    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )

    ax.legend(loc="upper right")

    save(fig, "08_ex_ante_allocation.png")

    # 09 - Risk-return scatter

    fig, ax = figure(
        "Risk-Return Landscape",
        "Annualized volatility versus CAGR",
    )

    for _, row in summary.iterrows():

        name = row["strategy"]

        ax.scatter(
            row["annual_volatility"],
            row["cagr"],
            color=color_for(name),
            s=180 if name == "EXP004 Optimized" else 90,
            label=SHORT[name],
        )

    ax.xaxis.set_major_formatter(
        PercentFormatter(1)
    )

    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )

    ax.set_xlabel("Annualized volatility")
    ax.set_ylabel("CAGR")
    ax.legend(fontsize=9)

    save(fig, "09_risk_return.png")

    # 10 and 11 - Bootstrap confidence intervals

    forest(
        reference,
        "cagr_difference",
        "CAGR Difference | Bootstrap Inference",
        "10_cagr_forest_plot.png",
    )

    forest(
        reference,
        "sharpe_difference",
        "Sharpe Difference | Bootstrap Inference",
        "11_sharpe_forest_plot.png",
    )

    # 12 - Statistical robustness heatmap

    data = tests.copy()

    data["configuration"] = (
        data["method"]
        + " / "
        + data["block_size"].astype(str)
    )

    data["comparison"] = (
        data["benchmark"].map(NAMES).map(SHORT)
        + " | "
        + data["metric"].map({
            "alpha": "Alpha",
            "cagr_difference": "CAGR",
            "sharpe_difference": "Sharpe",
        })
    )

    configurations = [
        f"{method} / {block}"
        for method in ["moving", "stationary"]
        for block in [21, 63, 126]
    ]

    adjusted = data.pivot(
        index="comparison",
        columns="configuration",
        values="p_value_holm",
    ).reindex(columns=configurations)

    raw = data.pivot(
        index="comparison",
        columns="configuration",
        values="p_value",
    ).reindex(
        index=adjusted.index,
        columns=configurations,
    )

    assert adjusted.shape == (24, 6)
    assert raw.shape == (24, 6)
    assert np.isfinite(adjusted.to_numpy()).all()
    assert np.isfinite(raw.to_numpy()).all()

    from matplotlib.colors import (
        ListedColormap,
        BoundaryNorm,
    )

    cmap = ListedColormap([
        "#FB7185",
        "#F59E0B",
        "#64748B",
        "#30445C",
    ])

    norm = BoundaryNorm(
        [0, 0.05, 0.10, 0.50, 1.000001],
        cmap.N,
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(22, 15),
        sharey=True,
    )

    fig.suptitle(
        "EXP004 | Statistical Robustness",
        fontsize=25,
        fontweight="bold",
        y=0.96,
    )

    fig.text(
        0.5, 0.91,
        "144 hypotheses | Paired block bootstrap | "
        "No significant Holm-adjusted results",
        ha="center",
        color=MUTED,
        fontsize=12,
    )

    for ax, matrix, title in [
        (axes[0], raw, "Unadjusted p-values"),
        (axes[1], adjusted, "Holm-adjusted p-values"),
    ]:

        image = ax.imshow(
            matrix.to_numpy(),
            cmap=cmap,
            norm=norm,
            aspect="auto",
        )

        ax.set_title(title)

        ax.set_xticks(
            np.arange(6),
            matrix.columns,
            rotation=35,
            ha="right",
            fontsize=9,
        )

        ax.set_yticks(
            np.arange(24),
            matrix.index,
            fontsize=9,
        )

        for i in range(24):

            for j in range(6):

                value = matrix.iloc[i, j]

                ax.text(
                    j, i,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=NAVY if value < 0.10 else WHITE,
                )

        ax.grid(False)

        colorbar = fig.colorbar(
            image,
            ax=ax,
            fraction=0.035,
            pad=0.025,
            ticks=[0.025, 0.075, 0.30, 0.75],
        )

        colorbar.ax.set_yticklabels([
            "< 0.05",
            "0.05-0.10",
            "0.10-0.50",
            "0.50-1.00",
        ])

    save(fig, "12_statistical_heatmap.png")

    # Final integrity manifest

    for root in [OPT, BENCH, STAT]:
        verify(root)

    files = sorted(OUTPUT.glob("*.png"))

    assert len(files) == 12

    manifest = "\n".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}"
        f"  {path.name}"
        for path in files
    ) + "\n"

    (OUTPUT / "SHA256SUMS.txt").write_bytes(
        manifest.encode("utf-8")
    )

    print("\n===== DASHBOARD INTEGRITY =====")
    print("Charts:", len(files))
    print("Resolution: 300 DPI")
    print("Source integrity: PASS")
    print("Output:", OUTPUT)

    print(
        "\nSTATUS: EXP004 RESEARCH DASHBOARD CREATED"
    )


if __name__ == "__main__":
    main()
