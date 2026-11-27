"""EXP005 economic performance dashboard.

ATR Quant ML - BUILD 012 K.6.2.
AlgoTradingResearch.com.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib

import numpy as np
import pandas as pd

from exp005_dashboard_style import new_figure, save_chart
from exp005_dashboard_data import (
    load_dashboard_inputs,
    verify_dashboard_inputs,
)

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
from PIL import Image

from analyze_regime_economics import (
    DIMENSIONS,
    BENCHMARKS,
    evaluate_scope,
    validate_partition,
    validate_metrics,
    comparison_table,
)


CHARTS = (
    "16_economic_performance_by_regime.png",
    "17_composite_regime_economic_performance.png",
    "18_benchmark_relative_performance.png",
    "19_return_risk_cost_attribution.png",
)

LABELS = {
    "exp004": "EXP004",
    "exp003_baseline": "EXP003",
    "buy_and_hold": "Buy & Hold",
    "passive_25": "Passive 25%",
    "passive_50": "Passive 50%",
    "passive_75": "Passive 75%",
    "exposure_matched": "Exposure matched",
    "volatility_matched": "Volatility matched",
    "walk_forward_ex_ante": "Walk-forward ex ante",
}

SELECTED = (
    "exp003_baseline",
    "exp004",
    "buy_and_hold",
    "walk_forward_ex_ante",
)

SIMPLE_DIMENSIONS = (
    "trend_regime",
    "volatility_regime",
    "drawdown_regime",
)


def digest(path):

    return hashlib.sha256(path.read_bytes()).hexdigest()


def ordered_regimes():

    return [
        (dimension, state)
        for dimension in SIMPLE_DIMENSIONS
        for state in DIMENSIONS[dimension]
    ]


def numeric(series):

    return series.to_numpy(dtype=np.float64)


def economic_tables(data):

    research = data.research
    settings = research.config["economic"]

    minimum = research.config["research"][
        "minimum_regime_observations"
    ]

    assert minimum == 100
    assert settings["ddof"] == 0
    assert settings["periods_per_year"] == 252
    assert settings["risk_free_rate"] == 0

    global_table, regimes, paired = evaluate_scope(
        research.market,
        research.strategies,
        settings,
        minimum,
        scope="pooled",
    )

    validate_partition(global_table, regimes)

    validate_metrics(
        pd.concat(
            [global_table, regimes],
            ignore_index=True,
        )
    )

    assert len(global_table) == 9
    assert len(regimes) == 324
    assert len(paired) == 288

    eligible = regimes.loc[
        regimes["minimum_sample_met"]
    ].copy()

    assert len(eligible) == 198

    active = eligible.loc[
        eligible["strategy"].eq("exp004")
    ]

    assert len(active) == 22

    composite = active.loc[
        active["dimension"].eq("composite_regime")
    ]

    assert len(composite) == 13
    assert composite["observations"].sum() == 6325

    relative = comparison_table(eligible)

    assert len(relative) == 176

    assert not relative.duplicated(
        ["dimension", "regime", "benchmark"]
    ).any()

    np.testing.assert_allclose(
        paired["net_log_return_delta"],
        paired["gross_log_return_delta"]
        + paired["log_cost_saving"],
        rtol=0,
        atol=1e-10,
    )

    reference = global_table.set_index("strategy")

    np.testing.assert_allclose(
        reference.loc[
            ["exp004", "exp003_baseline", "buy_and_hold"],
            "conditional_sharpe",
        ].to_numpy(dtype=float),
        [0.553723, 0.474561, 0.610735],
        rtol=0,
        atol=1e-6,
    )

    np.testing.assert_allclose(
        reference.loc[
            ["exp004", "exp003_baseline"],
            "turnover",
        ].to_numpy(dtype=float),
        [114.0, 214.0],
        rtol=0,
        atol=1e-10,
    )

    focus = composite.loc[
        composite["regime"].eq("bear|medium|stress")
    ].iloc[0]

    assert focus["observations"] == 224
    assert focus["invested_days"] == 31

    np.testing.assert_allclose(
        focus["conditional_sharpe"],
        1.018109,
        rtol=0,
        atol=1e-6,
    )

    print("Pooled metric rows:", len(global_table))
    print("Regime metric rows:", len(regimes))
    print("Paired attribution rows:", len(paired))
    print("Eligible regime comparisons:", len(relative))
    print("Economic diagnostic parity: PASS")

    return global_table, regimes, paired, eligible, relative


def plot_simple(regimes, configuration):

    theme = configuration["theme"]

    fig = new_figure(
        "Economic Performance by Market Regime",
        "6,824 historical observations | "
        "Conditional net-return metrics | Descriptive comparisons",
        configuration=configuration,
        width=16,
        height=10,
    )

    axes = fig.subplots(2, 2)

    metrics = (
        (
            "conditional_annualized_mean",
            "Annualized arithmetic mean",
            True,
        ),
        (
            "conditional_annualized_volatility",
            "Annualized volatility",
            True,
        ),
        (
            "conditional_sharpe",
            "Conditional Sharpe ratio",
            False,
        ),
        (
            "market_exposure",
            "Mean market exposure",
            True,
        ),
    )

    colors = (
        theme["muted"],
        theme["cyan"],
        theme["green"],
        theme["orange"],
    )

    keys = ordered_regimes()

    x = np.arange(len(keys), dtype=float)
    width = 0.19

    indexed = regimes.set_index(
        ["dimension", "regime", "strategy"]
    )

    for ax, (metric, title, percentage) in zip(
        axes.flat, metrics
    ):

        for j, strategy in enumerate(SELECTED):

            values = np.asarray([
                indexed.loc[
                    (dimension, state, strategy), metric
                ]
                for dimension, state in keys
            ], dtype=float)

            ax.bar(
                x + (j - 1.5) * width,
                values,
                width=width,
                color=colors[j],
                label=LABELS[strategy],
            )

        ax.set_title(title)
        ax.axhline(0, color=theme["muted"], linewidth=0.8)

        for boundary in (2.5, 5.5):

            ax.axvline(
                boundary,
                color=theme["muted"],
                linestyle=":",
                alpha=0.5,
            )

        ax.set_xticks(
            x,
            [state.title() for _, state in keys],
            rotation=25,
            ha="right",
        )

        if percentage:

            ax.yaxis.set_major_formatter(
                PercentFormatter(1.0)
            )

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.865),
        ncol=4,
        frameon=False,
    )

    fig.subplots_adjust(
        left=0.08,
        right=0.96,
        top=0.79,
        bottom=0.14,
        hspace=0.42,
        wspace=0.25,
    )

    return fig


def plot_composite(eligible, configuration):

    theme = configuration["theme"]

    active = eligible.loc[
        eligible["dimension"].eq("composite_regime")
        & eligible["strategy"].eq("exp004")
    ].sort_values(
        "conditional_sharpe",
        ascending=True,
    )

    assert len(active) == 13

    fig = new_figure(
        "Composite Regime Economic Performance",
        "13 eligible composite regimes | "
        "Minimum 100 observations | EXP004",
        configuration=configuration,
        width=16,
        height=10,
    )

    axes = fig.subplots(
        1,
        3,
        sharey=True,
        gridspec_kw={"width_ratios": [1.2, 1, 1]},
    )

    y = np.arange(len(active))

    labels = [
        f"{state}  (n={int(count):,})"
        for state, count in zip(
            active["regime"],
            active["observations"],
        )
    ]

    metrics = (
        ("conditional_sharpe", "Conditional Sharpe", False),
        (
            "conditional_annualized_mean",
            "Annualized mean",
            True,
        ),
        ("market_exposure", "Market exposure", True),
    )

    for ax, (metric, title, percentage) in zip(
        axes, metrics
    ):

        values = numeric(active[metric])

        colors = [
            theme["cyan"] if value >= 0 else theme["red"]
            for value in values
        ]

        if metric == "market_exposure":
            colors = [theme["green"]] * len(values)

        bars = ax.barh(
            y,
            values,
            color=colors,
            height=0.66,
        )

        for bar, state in zip(bars, active["regime"]):

            if state == "bear|medium|stress":

                bar.set_edgecolor(theme["orange"])
                bar.set_linewidth(2)

        ax.set_title(title)
        ax.axvline(0, color=theme["muted"], linewidth=0.8)
        ax.margins(x=0.12)

        if percentage:

            ax.xaxis.set_major_formatter(
                PercentFormatter(1.0)
            )

    axes[0].set_yticks(y, labels)

    for ax in axes[1:]:
        ax.tick_params(labelleft=False)

    fig.text(
        0.30,
        0.09,
        "Orange outline: post-hoc focus regime. "
        "Ranking is descriptive, not statistical evidence.",
        fontsize=10,
        color=theme["muted"],
    )

    fig.subplots_adjust(
        left=0.30,
        right=0.97,
        top=0.83,
        bottom=0.15,
        wspace=0.16,
    )

    return fig


def plot_relative(relative, eligible, configuration):

    theme = configuration["theme"]

    active = eligible.loc[
        eligible["strategy"].eq("exp004")
    ]

    keys = ordered_regimes()

    keys += [
        ("composite_regime", state)
        for state in DIMENSIONS["composite_regime"]
        if state in set(
            active.loc[
                active["dimension"].eq("composite_regime"),
                "regime",
            ]
        )
    ]

    assert len(keys) == 22

    indexed = relative.set_index(
        ["dimension", "regime", "benchmark"]
    )

    fig = new_figure(
        "Benchmark Relative Performance",
        "EXP004 minus eight benchmarks | "
        "22 eligible regimes | Descriptive differences",
        configuration=configuration,
        width=16,
        height=11,
    )

    axes = fig.subplots(1, 2)

    metrics = (
        (
            "conditional_sharpe_delta",
            "Conditional Sharpe difference",
        ),
        (
            "net_log_return_delta",
            "Cumulative net log-return difference",
        ),
    )

    for ax, (metric, title) in zip(axes, metrics):

        values = np.asarray([
            [
                indexed.loc[
                    (dimension, state, benchmark), metric
                ]
                for benchmark in BENCHMARKS
            ]
            for dimension, state in keys
        ], dtype=float)

        assert values.shape == (22, 8)
        assert np.isfinite(values).all()

        limit = max(float(np.abs(values).max()), 1e-12)

        image = ax.imshow(
            values,
            aspect="auto",
            cmap="RdYlGn",
            norm=TwoSlopeNorm(
                vmin=-limit,
                vcenter=0,
                vmax=limit,
            ),
        )

        ax.set_title(title)
        ax.grid(False)

        ax.set_xticks(
            np.arange(len(BENCHMARKS)),
            [LABELS[name] for name in BENCHMARKS],
            rotation=55,
            ha="right",
            fontsize=9,
        )

        ax.set_yticks(
            np.arange(len(keys)),
            [state for _, state in keys],
            fontsize=9,
        )

        if ax is axes[1]:
            ax.tick_params(labelleft=False)

        for i in range(values.shape[0]):

            for j in range(values.shape[1]):

                rgba = image.cmap(image.norm(values[i, j]))

                luminance = (
                    0.299 * rgba[0]
                    + 0.587 * rgba[1]
                    + 0.114 * rgba[2]
                )

                ax.text(
                    j,
                    i,
                    f"{values[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=(
                        "black" if luminance > 0.55
                        else "white"
                    ),
                )

        for boundary in (2.5, 5.5, 8.5):

            ax.axhline(
                boundary,
                color=theme["white"],
                linewidth=1.1,
            )

        fig.colorbar(
            image,
            ax=ax,
            fraction=0.045,
            pad=0.025,
        )

    fig.subplots_adjust(
        left=0.19,
        right=0.97,
        top=0.83,
        bottom=0.23,
        wspace=0.18,
    )

    fig.text(
        0.19,
        0.075,
        "Positive differences favor EXP004. "
        "No statistical significance is implied.",
        fontsize=10,
        color=theme["muted"],
    )

    return fig


def plot_attribution(regimes, paired, configuration):

    theme = configuration["theme"]

    fig = new_figure(
        "Return, Risk and Cost Attribution",
        "EXP004 | Three separate regime partitions | "
        "Frozen historical strategy returns",
        configuration=configuration,
        width=16,
        height=11,
    )

    axes = fig.subplots(3, 3)

    active = regimes.loc[
        regimes["strategy"].eq("exp004")
    ]

    baseline = paired.loc[
        paired["benchmark"].eq("exp003_baseline")
    ]

    for i, dimension in enumerate(SIMPLE_DIMENSIONS):

        states = DIMENSIONS[dimension]

        table = (
            active.loc[active["dimension"].eq(dimension)]
            .set_index("regime")
            .loc[states]
        )

        comparison = (
            baseline.loc[
                baseline["dimension"].eq(dimension)
            ]
            .set_index("regime")
            .loc[states]
        )

        x = np.arange(len(states))
        width = 0.34

        ax = axes[i, 0]

        ax.bar(
            x - width / 2,
            numeric(table["gross_log_return"]),
            width,
            color=theme["muted"],
            label="Gross log return",
        )

        ax.bar(
            x + width / 2,
            numeric(table["net_log_return"]),
            width,
            color=theme["cyan"],
            label="Net log return",
        )

        ax.set_ylabel(
            dimension.replace("_regime", "").title()
            + "\nLog return"
        )

        ax = axes[i, 1]

        ax.bar(
            x - width / 2,
            numeric(table["observation_weight"]),
            width,
            color=theme["muted"],
            label="Observation share",
        )

        ax.bar(
            x + width / 2,
            numeric(table["variance_share"]),
            width,
            color=theme["orange"],
            label="Variance share",
        )

        ax.yaxis.set_major_formatter(
            PercentFormatter(1.0)
        )

        ax.set_ylim(0, 1.05)

        ax = axes[i, 2]

        gross = numeric(
            comparison["gross_log_return_delta"]
        )

        saving = numeric(
            comparison["log_cost_saving"]
        )

        net = numeric(
            comparison["net_log_return_delta"]
        )

        ax.bar(
            x - 0.23,
            gross,
            0.22,
            color=theme["cyan"],
            label="Gross difference",
        )

        ax.bar(
            x,
            saving,
            0.22,
            color=theme["green"],
            label="Cost saving",
        )

        ax.bar(
            x + 0.23,
            net,
            0.22,
            color=theme["orange"],
            label="Net difference",
        )

        np.testing.assert_allclose(
            gross + saving,
            net,
            rtol=0,
            atol=1e-10,
        )

        for ax in axes[i]:

            ax.set_xticks(
                x,
                [state.title() for state in states],
            )

            ax.axhline(
                0,
                color=theme["muted"],
                linewidth=0.8,
            )

    titles = (
        "Gross and net log return",
        "Risk concentration",
        "EXP004 vs EXP003",
    )

    for j, title in enumerate(titles):

        axes[0, j].set_title(title)

        axes[0, j].legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            fontsize=8,
            ncol=2,
            frameon=False,
        )

    fig.subplots_adjust(
        left=0.09,
        right=0.97,
        top=0.83,
        bottom=0.12,
        hspace=0.65,
        wspace=0.30,
    )

    fig.text(
        0.09,
        0.075,
        "Each row partitions the same historical sample. "
        "Contributions must not be added across rows.",
        fontsize=10,
        color=theme["muted"],
    )

    return fig


def validate_png(path):

    with Image.open(path) as image:

        assert image.format == "PNG"
        assert image.width == 4800

        dpi = image.info.get("dpi")

        assert dpi is not None

        np.testing.assert_allclose(
            dpi,
            (300, 300),
            rtol=0,
            atol=0.1,
        )

        dimensions = image.size

        image.verify()

    return dimensions


def main():

    print("ATR QUANT ML | BUILD 012 K.6.2 | EXP005")
    print("ECONOMIC PERFORMANCE DASHBOARD")

    data = load_dashboard_inputs()
    configuration = data.configuration

    output = Path(
        configuration["artifacts"]["dashboard_directory"]
    )

    assert output.is_dir()

    existing = sorted(output.glob("*.png"))

    assert len(existing) == 15

    assert [
        int(path.name.split("_", 1)[0])
        for path in existing
    ] == list(range(1, 16))

    previous_hashes = {
        path.name: digest(path)
        for path in existing
    }

    assert not any(
        (output / name).exists()
        for name in CHARTS
    )

    verify_dashboard_inputs(data)

    _, regimes, paired, eligible, relative = economic_tables(
        data
    )

    generators = (
        lambda: plot_simple(regimes, configuration),
        lambda: plot_composite(eligible, configuration),
        lambda: plot_relative(
            relative, eligible, configuration
        ),
        lambda: plot_attribution(
            regimes, paired, configuration
        ),
    )

    published = []

    with TemporaryDirectory(
        prefix="exp005_economic_",
        dir=output.parent,
    ) as temporary:

        staging = Path(temporary)

        for name, generator in zip(CHARTS, generators):

            fig = generator()

            destination = save_chart(
                fig,
                staging / name,
                configuration,
            )

            dimensions = validate_png(destination)

            print(
                f"Generated: {name} | "
                f"{dimensions[0]} x {dimensions[1]}"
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

            verify_dashboard_inputs(data)

        except BaseException:

            for path in published:
                path.unlink(missing_ok=True)

            raise

    print("\n===== FINAL VALIDATION =====")
    print("Historical observations:", len(data.research.market))
    print("Economic strategies:", len(data.research.strategies))
    print("Eligible regimes: 22")
    print("Eligible composite regimes: 13")
    print("Generated charts:", len(CHARTS))
    print("Dashboard charts:", len(list(output.glob("*.png"))))
    print("Rendering DPI: 300")
    print("Economic diagnostic parity: PASS")
    print("Previous chart integrity: PASS")
    print("Frozen input integrity: PASS")
    print("Model retraining: NO")
    print("Strategy recalculation: NO")
    print("Portfolio optimization: NO")
    print("Bootstrap reexecution: NO")
    print("Final holdout used: NO")
    print("STATUS: BUILD 012 K.6.2 ECONOMIC CHARTS GENERATED")


if __name__ == "__main__":

    main()
