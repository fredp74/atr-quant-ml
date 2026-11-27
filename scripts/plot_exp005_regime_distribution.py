"""EXP005 regime distribution and transition charts.

ATR Quant ML - BUILD 012 K.3.
AlgoTradingResearch.
"""

import hashlib
import tempfile

from pathlib import Path

import numpy as np
import pandas as pd

from exp005_dashboard_style import (
    new_figure,
    save_chart,
)

from exp005_dashboard_data import (
    load_dashboard_inputs,
    verify_dashboard_inputs,
)

from plot_exp005_market_regimes import (
    CHARTS as PREVIOUS_CHARTS,
    DIMENSIONS,
    validate_market,
)

from matplotlib.ticker import PercentFormatter

from PIL import Image

CHARTS = (
    "05_regime_distribution.png",
    "06_composite_regime_frequency.png",
    "07_regime_transition_matrices.png",
    "08_regime_episode_duration.png",
)

LABELS = {
    "trend_regime": "Trend",
    "volatility_regime": "Volatility",
    "drawdown_regime": "Drawdown",
}

def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def colors(theme):

    return [
        theme["green"],
        theme["orange"],
        theme["red"],
    ]

def plot_distribution(data, output):

    market = data.research.market
    config = data.configuration
    theme = config["theme"]

    fig = new_figure(
        "Market Regime Distribution",
        "Historical frequencies | Full sample and validation folds",
        configuration=config,
        width=16,
        height=9,
    )

    axes = fig.subplots(
        2,
        3,
        gridspec_kw={
            "height_ratios": [3, 2],
            "hspace": 0.45,
            "wspace": 0.30,
        },
    )

    for column, (dimension, states) in enumerate(
        DIMENSIONS.items()
    ):

        counts = (
            market[dimension]
            .value_counts()
            .reindex(states, fill_value=0)
        )

        frequencies = counts / len(market)

        assert counts.sum() == 6824

        ax = axes[0, column]

        bars = ax.bar(
            [state.title() for state in states],
            frequencies,
            color=colors(theme),
            width=0.65,
        )

        ax.set_title(LABELS[dimension])
        ax.set_ylim(0, 1.0)

        ax.yaxis.set_major_formatter(
            PercentFormatter(1.0)
        )

        for bar, count, frequency in zip(
            bars, counts, frequencies
        ):

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.025,
                f"{frequency:.1%}\n{count:,}",
                ha="center",
                fontsize=10,
            )

        fold_counts = pd.crosstab(
            market["fold"],
            market[dimension],
        ).reindex(
            columns=states,
            fill_value=0,
        )

        fold_frequency = fold_counts.div(
            fold_counts.sum(axis=1),
            axis=0,
        )

        np.testing.assert_allclose(
            fold_frequency.sum(axis=1),
            1.0,
        )

        ax = axes[1, column]

        bottom = np.zeros(len(fold_frequency))

        for state, color in zip(
            states, colors(theme)
        ):

            values = fold_frequency[
                state
            ].to_numpy()

            ax.bar(
                [
                    f"F{fold}"
                    for fold in fold_frequency.index
                ],
                values,
                bottom=bottom,
                color=color,
                width=0.65,
                label=state.title(),
            )

            for index, value in enumerate(values):

                if value >= 0.08:

                    ax.text(
                        index,
                        bottom[index] + value / 2,
                        f"{value:.0%}",
                        ha="center",
                        va="center",
                        fontsize=9,
                        color=theme["navy"],
                        fontweight="bold",
                    )

            bottom += values

        ax.set_ylim(0, 1)
        ax.set_title("Distribution by fold")

        ax.yaxis.set_major_formatter(
            PercentFormatter(1.0)
        )

    return save_chart(
        fig,
        output / CHARTS[0],
        config,
    )

def plot_composite(data, output):

    market = data.research.market
    config = data.configuration
    theme = config["theme"]

    minimum = data.research.config[
        "research"
    ]["minimum_regime_observations"]

    counts = (
        market["composite_regime"]
        .value_counts()
        .sort_values(ascending=True)
    )

    assert counts.sum() == 6824

    eligible = counts >= minimum

    fig = new_figure(
        "Composite Regime Frequency",
        (
            "Trend | Volatility | Drawdown "
            f"| Eligibility threshold: {minimum} observations"
        ),
        configuration=config,
        width=16,
        height=10,
    )

    ax = fig.add_subplot(111)

    fig.subplots_adjust(left=0.23)

    bars = ax.barh(
        counts.index,
        counts.values,
        color=[
            theme["cyan"] if flag
            else theme["muted"]
            for flag in eligible
        ],
        height=0.68,
    )

    ax.axvline(
        minimum,
        color=theme["orange"],
        linestyle="--",
        linewidth=1.5,
        label=f"Minimum: {minimum}",
    )

    maximum = counts.max()

    ax.set_xlim(0, maximum * 1.28)

    for bar, count in zip(bars, counts):

        ax.text(
            count + maximum * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,} ({count / len(market):.1%})",
            va="center",
            fontsize=9,
        )

    ax.set_xlabel("Historical observations")

    ax.legend(loc="lower right")

    ax.set_title(
        f"{len(counts)} observed combinations | "
        f"{eligible.sum()} eligible | "
        f"{(~eligible).sum()} below threshold"
    )

    print("Observed composite regimes:", len(counts))
    print("Eligible composite regimes:", eligible.sum())

    print("\nComposite regime frequencies:")
    print(counts.sort_values(ascending=False).to_string())

    return save_chart(
        fig,
        output / CHARTS[1],
        config,
    )

def transition_counts(market, dimension, states):

    previous = market[dimension].shift(1)

    same_fold = market["fold"].eq(
        market["fold"].shift(1)
    )

    matrix = pd.crosstab(
        previous[same_fold],
        market.loc[same_fold, dimension],
    ).reindex(
        index=states,
        columns=states,
        fill_value=0,
    )

    expected = len(market) - market["fold"].nunique()

    assert matrix.to_numpy().sum() == expected

    return matrix

def plot_transitions(data, output):

    market = data.research.market
    config = data.configuration
    theme = config["theme"]

    fig = new_figure(
        "Market Regime Transition Matrices",
        (
            "Empirical next-observation transitions "
            "| Within-fold pairs only | Descriptive estimates"
        ),
        configuration=config,
        width=16,
        height=7,
    )

    axes = fig.subplots(
        1,
        3,
        gridspec_kw={"wspace": 0.35},
    )

    fig.subplots_adjust(
        bottom=0.20,
        top=0.78,
    )

    for ax, (dimension, states) in zip(
        axes, DIMENSIONS.items()
    ):

        counts = transition_counts(
            market, dimension, states
        )

        totals = counts.sum(axis=1)

        probabilities = counts.div(
            totals.replace(0, np.nan),
            axis=0,
        )

        np.testing.assert_allclose(
            probabilities.loc[
                totals > 0
            ].sum(axis=1),
            1.0,
        )

        image = ax.imshow(
            probabilities.to_numpy(),
            cmap="Blues",
            vmin=0,
            vmax=1,
        )

        for row in range(len(states)):

            for column in range(len(states)):

                value = probabilities.iloc[
                    row, column
                ]

                count = counts.iloc[row, column]

                label = (
                    f"{value:.1%}\n(n={count:,})"
                    if np.isfinite(value)
                    else "N/A"
                )

                ax.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                    fontsize=11,
                    color=(
                        "white"
                        if value > 0.55
                        else "#0B1729"
                    ),
                )

        ax.set_xticks(
            range(len(states)),
            [state.title() for state in states],
        )

        ax.set_yticks(
            range(len(states)),
            [state.title() for state in states],
        )

        ax.set_xlabel("Next regime")
        ax.set_ylabel("Current regime")

        ax.set_title(LABELS[dimension])
        ax.grid(False)

        print(f"\n{dimension} transition counts:")
        print(counts.to_string())

        print("Transition probabilities:")
        print(
            probabilities.round(6).to_string()
        )

    colorbar = fig.colorbar(
        image,
        ax=list(axes),
        orientation="horizontal",
        fraction=0.06,
        pad=0.18,
        aspect=45,
    )

    colorbar.ax.xaxis.set_major_formatter(
        PercentFormatter(1.0)
    )

    colorbar.set_label("Transition frequency")

    return save_chart(
        fig,
        output / CHARTS[2],
        config,
    )

def episode_table(market, dimension):

    changed = (
        market[dimension].ne(
            market[dimension].shift(1)
        )
        | market["fold"].ne(
            market["fold"].shift(1)
        )
    ).fillna(True)

    # Explicit integer conversion for PyArrow compatibility.
    identifiers = np.cumsum(
        changed.to_numpy(dtype=np.int64),
        dtype=np.int64,
    )

    episodes = (
        market.assign(episode=identifiers)
        .groupby("episode", sort=True)
        .agg(
            regime=(dimension, "first"),
            fold=("fold", "first"),
            duration=(dimension, "size"),
        )
        .reset_index(drop=True)
    )

    episodes["boundary_fragment"] = False

    for _, group in episodes.groupby("fold"):

        episodes.loc[
            [group.index[0], group.index[-1]],
            "boundary_fragment",
        ] = True

    assert episodes["duration"].sum() == len(market)
    assert episodes["duration"].gt(0).all()

    return episodes

def plot_episodes(data, output):

    market = data.research.market
    config = data.configuration
    theme = config["theme"]

    fig = new_figure(
        "Market Regime Episode Duration",
        (
            "Observed within-fold episode fragments "
            "| Duration measured in trading observations"
        ),
        configuration=config,
        width=16,
        height=8,
    )

    axes = fig.subplots(
        1,
        3,
        gridspec_kw={"wspace": 0.30},
    )

    for ax, (dimension, states) in zip(
        axes, DIMENSIONS.items()
    ):

        episodes = episode_table(
            market, dimension
        )

        values = [
            episodes.loc[
                episodes["regime"].eq(state),
                "duration",
            ].to_numpy()
            for state in states
        ]

        assert all(len(value) > 0 for value in values)

        box = ax.boxplot(
            values,
            patch_artist=True,
            showfliers=True,
            widths=0.55,
            medianprops={
                "color": theme["white"],
                "linewidth": 2,
            },
            whiskerprops={
                "color": theme["muted"],
            },
            capprops={
                "color": theme["muted"],
            },
            flierprops={
                "marker": "o",
                "markersize": 3,
                "markeredgecolor": theme["muted"],
                "alpha": 0.5,
            },
        )

        for patch, color in zip(
            box["boxes"], colors(theme)
        ):

            patch.set_facecolor(color)
            patch.set_alpha(0.75)

        ax.set_xticks(
            range(1, len(states) + 1),
            [
                f"{state.title()}\nn={len(value)}"
                for state, value in zip(
                    states, values
                )
            ],
        )

        ax.set_yscale("log")
        ax.set_ylabel("Observations (log scale)")
        ax.set_title(LABELS[dimension])

        summary = (
            episodes.groupby("regime")
            .agg(
                episodes=("duration", "size"),
                mean=("duration", "mean"),
                median=("duration", "median"),
                maximum=("duration", "max"),
                boundary_fragments=(
                    "boundary_fragment", "sum"
                ),
            )
        )

        print(f"\n{dimension} episode summary:")
        print(summary.round(4).to_string())

    fig.text(
        0.09,
        0.075,
        (
            "Episodes touching fold boundaries may be truncated. "
            "These are observed durations, not unbiased "
            "estimates of complete regime lifetimes."
        ),
        fontsize=9,
        color=theme["muted"],
    )

    return save_chart(
        fig,
        output / CHARTS[3],
        config,
    )

def main():

    print("===== EXP005 REGIME DISTRIBUTION CHARTS =====")

    data = load_dashboard_inputs()

    validate_market(data.research.market)

    output = Path(
        data.configuration["artifacts"][
            "dashboard_directory"
        ]
    )

    assert output.is_dir()

    assert {
        path.name for path in output.iterdir()
    } == set(PREVIOUS_CHARTS)

    previous_hashes = {
        name: sha256(output / name)
        for name in PREVIOUS_CHARTS
    }

    functions = (
        plot_distribution,
        plot_composite,
        plot_transitions,
        plot_episodes,
    )

    with tempfile.TemporaryDirectory(
        prefix="exp005_k3_",
        dir=output.parent,
    ) as temporary:

        staging = Path(temporary)

        for function in functions:

            path = function(data, staging)

            with Image.open(path) as image:

                assert image.format == "PNG"
                assert image.width == 4800

                dpi = image.info.get("dpi")

                assert dpi is not None

                assert all(
                    abs(value - 300) < 0.1
                    for value in dpi
                )

                print(
                    f"\n{path.name}: "
                    f"{image.width}x{image.height}"
                )

                image.verify()

            print("SHA256:", sha256(path))

        assert {
            path.name for path in staging.iterdir()
        } == set(CHARTS)

        verify_dashboard_inputs(data)

        assert previous_hashes == {
            name: sha256(output / name)
            for name in PREVIOUS_CHARTS
        }

        published = []

        try:

            for name in CHARTS:

                destination = output / name

                if destination.exists():
                    raise FileExistsError(destination)

                (staging / name).rename(destination)

                published.append(destination)

            verify_dashboard_inputs(data)

            assert previous_hashes == {
                name: sha256(output / name)
                for name in PREVIOUS_CHARTS
            }

            assert {
                path.name for path in output.iterdir()
            } == set(PREVIOUS_CHARTS + CHARTS)

        except Exception:

            for path in published:
                path.unlink()

            raise

    print("\n===== FINAL VALIDATION =====")

    print("New charts generated: 4")
    print("Total dashboard charts: 8")
    print("Regime population accounting: PASS")
    print("Transition accounting: PASS")
    print("Episode duration accounting: PASS")
    print("Previous chart integrity: PASS")
    print("Frozen input integrity: PASS")
    print("PNG resolution: PASS")
    print("Historical bootstrap repeated: NO")
    print("Final holdout accessed: NO")

    print(
        "STATUS: BUILD 012 K.3 "
        "REGIME DISTRIBUTION CHARTS GENERATED"
    )

if __name__ == "__main__":

    main()
