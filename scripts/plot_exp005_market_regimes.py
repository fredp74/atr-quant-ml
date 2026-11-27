"""EXP005 historical market regime charts.

ATR Quant ML - BUILD 012 K.2.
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

import matplotlib.dates as mdates
import matplotlib.image as mpimg

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter


CHARTS = (
    "01_market_regime_timeline.png",
    "02_trend_regime_classification.png",
    "03_rolling_volatility_regimes.png",
    "04_market_drawdown_regimes.png",
)

DIMENSIONS = {
    "trend_regime": (
        "bull", "sideways", "bear",
    ),
    "volatility_regime": (
        "low", "medium", "high",
    ),
    "drawdown_regime": (
        "normal", "correction", "stress",
    ),
}

EXPECTED_COUNTS = {
    "trend_regime": (4856, 764, 1204),
    "volatility_regime": (3886, 2031, 907),
    "drawdown_regime": (4447, 972, 1405),
}

REQUIRED_COLUMNS = (
    "fold",
    "market_index",
    "running_peak",
    "market_drawdown",
    "trend_sma",
    "trend_distance",
    "trend_regime",
    "annualized_volatility",
    "volatility_regime",
    "drawdown_regime",
)


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def validate_market(market):

    assert len(market) == 6824
    assert isinstance(market.index, pd.DatetimeIndex)
    assert market.index.is_unique
    assert market.index.is_monotonic_increasing

    assert market.index.min() == pd.Timestamp(
        "1995-02-03"
    )

    assert market.index.max() == pd.Timestamp(
        "2022-03-11"
    )

    assert set(REQUIRED_COLUMNS).issubset(
        market.columns
    )

    assert not market[
        list(REQUIRED_COLUMNS)
    ].isna().any().any()

    numeric = market[
        [
            "market_index",
            "running_peak",
            "market_drawdown",
            "trend_sma",
            "trend_distance",
            "annualized_volatility",
        ]
    ]

    assert np.isfinite(numeric.to_numpy()).all()

    assert market["market_index"].gt(0).all()
    assert market["trend_sma"].gt(0).all()
    assert market["annualized_volatility"].ge(0).all()
    assert market["market_drawdown"].le(0).all()

    np.testing.assert_allclose(
        market["market_drawdown"],
        market["market_index"]
        / market["running_peak"] - 1.0,
        rtol=1e-10,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        market["trend_distance"],
        market["market_index"]
        / market["trend_sma"] - 1.0,
        rtol=1e-10,
        atol=1e-12,
    )

    assert market["fold"].value_counts().to_dict() == {
        2: 1706,
        3: 1706,
        4: 1706,
        5: 1706,
    }

    for dimension, states in DIMENSIONS.items():

        assert set(market[dimension]) == set(states)

        counts = (
            market[dimension]
            .value_counts()
            .reindex(states)
        )

        np.testing.assert_array_equal(
            counts.to_numpy(),
            EXPECTED_COUNTS[dimension],
        )

    print("Market schema: PASS")
    print("Market indicator identities: PASS")
    print("Regime population accounting: PASS")


def regime_colors(theme):

    return (
        theme["green"],
        theme["orange"],
        theme["red"],
    )


def format_dates(ax, market):

    ax.set_xlim(
        market.index[0],
        market.index[-1],
    )

    ax.xaxis.set_major_locator(
        mdates.YearLocator(3)
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%Y")
    )


def add_fold_boundaries(
    ax,
    market,
    theme,
    labels=False,
):

    groups = list(
        market.groupby("fold", sort=True)
    )

    for index, (fold, group) in enumerate(groups):

        start = group.index[0]
        end = group.index[-1]

        if index > 0:

            ax.axvline(
                start,
                color=theme["muted"],
                linestyle="--",
                linewidth=0.9,
                alpha=0.65,
                zorder=5,
            )

        if labels:

            midpoint = start + (end - start) / 2

            ax.text(
                midpoint,
                0.96,
                f"Fold {fold}",
                transform=ax.get_xaxis_transform(),
                color=theme["muted"],
                fontsize=9,
                ha="center",
                va="top",
                zorder=6,
            )


def regime_strip(
    ax,
    market,
    dimension,
    theme,
):

    states = DIMENSIONS[dimension]

    mapping = {
        state: index
        for index, state in enumerate(states)
    }

    values = (
        market[dimension]
        .map(mapping)
        .to_numpy(dtype=float)
    )

    assert np.isfinite(values).all()

    dates = mdates.date2num(
        market.index.to_pydatetime()
    )

    edges = np.empty(len(dates) + 1)

    edges[1:-1] = (
        dates[:-1] + dates[1:]
    ) / 2.0

    edges[0] = dates[0]
    edges[-1] = dates[-1]

    ax.pcolormesh(
        edges,
        [0, 1],
        values.reshape(1, -1),
        cmap=ListedColormap(
            regime_colors(theme)
        ),
        vmin=-0.5,
        vmax=2.5,
        shading="flat",
        rasterized=True,
    )

    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.grid(False)

    add_fold_boundaries(
        ax, market, theme
    )


def regime_legend(
    ax,
    market,
    dimension,
    theme,
):

    handles = []

    for state, color in zip(
        DIMENSIONS[dimension],
        regime_colors(theme),
    ):

        count = int(
            market[dimension].eq(state).sum()
        )

        percentage = (
            100.0 * count / len(market)
        )

        handles.append(
            Patch(
                facecolor=color,
                label=(
                    f"{state.title()} "
                    f"{percentage:.1f}%"
                ),
            )
        )

    ax.legend(
        handles=handles,
        loc="upper right",
        ncol=3,
        fontsize=9,
        framealpha=0.95,
    )


def plot_timeline(data, output):

    config = data.configuration
    theme = config["theme"]
    market = data.research.market

    fig = new_figure(
        "Historical Market Regime Timeline",
        (
            "EXP005 | 6,824 validation observations "
            "| 1995-2022 | Folds 2-5"
        ),
        configuration=config,
        width=16,
        height=9,
    )

    axes = fig.subplots(
        4,
        1,
        sharex=True,
        gridspec_kw={
            "height_ratios": [5, 1, 1, 1],
            "hspace": 0.22,
        },
    )

    ax = axes[0]

    ax.plot(
        market.index,
        market["market_index"],
        color=theme["cyan"],
        linewidth=1.15,
        label="Causal reconstructed market index",
    )

    ax.set_yscale("log")
    ax.set_ylabel("Index level (log scale)")

    ax.legend(
        loc="upper left",
        fontsize=9,
    )

    add_fold_boundaries(
        ax,
        market,
        theme,
        labels=True,
    )

    labels = (
        "Trend",
        "Volatility",
        "Drawdown",
    )

    for strip, dimension, label in zip(
        axes[1:],
        DIMENSIONS,
        labels,
    ):

        regime_strip(
            strip,
            market,
            dimension,
            theme,
        )

        strip.set_ylabel(
            label,
            rotation=0,
            ha="right",
            va="center",
        )

        legend_text = "   |   ".join(
            state.title()
            for state in DIMENSIONS[dimension]
        )

        strip.set_title(
            legend_text,
            loc="left",
            fontsize=9,
            color=theme["muted"],
            pad=4,
        )

    format_dates(axes[-1], market)

    fig.text(
        0.09,
        0.075,
        (
            "Green / orange / red denote the three "
            "ordered states in each dimension. "
            "Dashed lines mark fold boundaries."
        ),
        fontsize=9,
        color=theme["muted"],
    )

    return save_chart(
        fig,
        output / CHARTS[0],
        config,
    )


def plot_trend(data, output):

    config = data.configuration
    theme = config["theme"]
    market = data.research.market

    settings = data.research.config["trend"]

    window = settings["moving_average_window"]
    band = settings["neutral_band"]

    fig = new_figure(
        "Trend Regime Classification",
        (
            f"Causal market index | SMA{window} "
            f"| Neutral band +/-{band:.0%}"
        ),
        configuration=config,
        width=16,
        height=9,
    )

    top, bottom, strip = fig.subplots(
        3,
        1,
        sharex=True,
        gridspec_kw={
            "height_ratios": [4, 3, 0.55],
            "hspace": 0.14,
        },
    )

    sma = market["trend_sma"].to_numpy(
        dtype=float
    )

    top.fill_between(
        market.index,
        sma * (1.0 - band),
        sma * (1.0 + band),
        color=theme["orange"],
        alpha=0.20,
        label="Neutral band",
    )

    top.plot(
        market.index,
        market["market_index"],
        color=theme["cyan"],
        linewidth=1.05,
        label="Reconstructed market index",
    )

    top.plot(
        market.index,
        sma,
        color=theme["orange"],
        linewidth=1.3,
        label=f"SMA{window}",
    )

    top.set_yscale("log")
    top.set_ylabel("Index level (log scale)")
    top.legend(loc="upper left", fontsize=9)

    bottom.axhspan(
        -band,
        band,
        color=theme["orange"],
        alpha=0.16,
    )

    bottom.plot(
        market.index,
        market["trend_distance"],
        color=theme["cyan"],
        linewidth=0.85,
    )

    for threshold in (-band, band):

        bottom.axhline(
            threshold,
            color=theme["orange"],
            linestyle="--",
            linewidth=1.0,
        )

    bottom.axhline(
        0,
        color=theme["muted"],
        linewidth=0.8,
    )

    bottom.set_ylabel("Distance from SMA")
    bottom.yaxis.set_major_formatter(
        PercentFormatter(1.0)
    )

    regime_legend(
        bottom,
        market,
        "trend_regime",
        theme,
    )

    for ax in (top, bottom):

        add_fold_boundaries(
            ax, market, theme
        )

    regime_strip(
        strip,
        market,
        "trend_regime",
        theme,
    )

    format_dates(strip, market)

    return save_chart(
        fig,
        output / CHARTS[1],
        config,
    )


def plot_volatility(data, output):

    config = data.configuration
    theme = config["theme"]
    market = data.research.market

    settings = data.research.config["volatility"]

    low = settings["low_threshold"]
    high = settings["high_threshold"]
    window = settings["rolling_window"]

    volatility = market["annualized_volatility"]

    maximum = float(volatility.max())
    upper = max(high * 1.2, maximum * 1.10)

    fig = new_figure(
        "Rolling Volatility Regimes",
        (
            f"{window}-session annualized volatility "
            f"| Thresholds: {low:.0%} and {high:.0%}"
        ),
        configuration=config,
        width=16,
        height=8,
    )

    ax, strip = fig.subplots(
        2,
        1,
        sharex=True,
        gridspec_kw={
            "height_ratios": [8, 0.6],
            "hspace": 0.12,
        },
    )

    for lower, higher, color in (
        (0.0, low, theme["green"]),
        (low, high, theme["orange"]),
        (high, upper, theme["red"]),
    ):

        ax.axhspan(
            lower,
            higher,
            color=color,
            alpha=0.10,
        )

    ax.plot(
        market.index,
        volatility,
        color=theme["cyan"],
        linewidth=0.95,
    )

    for threshold, color in (
        (low, theme["orange"]),
        (high, theme["red"]),
    ):

        ax.axhline(
            threshold,
            color=color,
            linestyle="--",
            linewidth=1.1,
        )

    peak_date = volatility.idxmax()

    ax.scatter(
        [peak_date],
        [maximum],
        color=theme["red"],
        s=30,
        zorder=7,
    )

    ax.annotate(
        f"Peak: {maximum:.2%}",
        xy=(peak_date, maximum),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        color=theme["white"],
        fontsize=10,
    )

    ax.set_ylim(0, upper)
    ax.set_ylabel("Annualized volatility")

    ax.yaxis.set_major_formatter(
        PercentFormatter(1.0)
    )

    regime_legend(
        ax,
        market,
        "volatility_regime",
        theme,
    )

    add_fold_boundaries(
        ax, market, theme
    )

    regime_strip(
        strip,
        market,
        "volatility_regime",
        theme,
    )

    format_dates(strip, market)

    return save_chart(
        fig,
        output / CHARTS[2],
        config,
    )


def plot_drawdown(data, output):

    config = data.configuration
    theme = config["theme"]
    market = data.research.market

    settings = data.research.config["drawdown"]

    correction = -settings["correction_threshold"]
    stress = -settings["stress_threshold"]

    drawdown = market["market_drawdown"]

    minimum = float(drawdown.min())
    lower = min(stress * 1.2, minimum * 1.12)

    fig = new_figure(
        "Market Drawdown Regimes",
        (
            "Causal reconstructed market index "
            f"| Correction: {correction:.0%} "
            f"| Stress: {stress:.0%}"
        ),
        configuration=config,
        width=16,
        height=8,
    )

    ax, strip = fig.subplots(
        2,
        1,
        sharex=True,
        gridspec_kw={
            "height_ratios": [8, 0.6],
            "hspace": 0.12,
        },
    )

    for bottom, top, color in (
        (correction, 0.0, theme["green"]),
        (stress, correction, theme["orange"]),
        (lower, stress, theme["red"]),
    ):

        ax.axhspan(
            bottom,
            top,
            color=color,
            alpha=0.10,
        )

    ax.fill_between(
        market.index,
        drawdown.to_numpy(dtype=float),
        0,
        color=theme["red"],
        alpha=0.22,
    )

    ax.plot(
        market.index,
        drawdown,
        color=theme["red"],
        linewidth=0.95,
    )

    for threshold, color in (
        (correction, theme["orange"]),
        (stress, theme["red"]),
    ):

        ax.axhline(
            threshold,
            color=color,
            linestyle="--",
            linewidth=1.1,
        )

    trough_date = drawdown.idxmin()

    ax.scatter(
        [trough_date],
        [minimum],
        color=theme["white"],
        s=30,
        zorder=7,
    )

    ax.annotate(
        f"Maximum drawdown: {minimum:.2%}",
        xy=(trough_date, minimum),
        xytext=(0, -16),
        textcoords="offset points",
        ha="center",
        color=theme["white"],
        fontsize=10,
    )

    ax.set_ylim(lower, 0.0)
    ax.set_ylabel("Drawdown from running peak")

    ax.yaxis.set_major_formatter(
        PercentFormatter(1.0)
    )

    regime_legend(
        ax,
        market,
        "drawdown_regime",
        theme,
    )

    add_fold_boundaries(
        ax, market, theme
    )

    regime_strip(
        strip,
        market,
        "drawdown_regime",
        theme,
    )

    format_dates(strip, market)

    return save_chart(
        fig,
        output / CHARTS[3],
        config,
    )


def main():

    print("===== EXP005 MARKET REGIME CHARTS =====")

    data = load_dashboard_inputs()

    validate_market(data.research.market)

    output = Path(
        data.configuration["artifacts"][
            "dashboard_directory"
        ]
    )

    if output.exists():

        raise FileExistsError(
            f"Dashboard already exists: {output}"
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix="exp005_k2_",
        dir=output.parent,
    ) as temporary:

        staging = Path(temporary) / "dashboard"

        staging.mkdir()

        functions = (
            plot_timeline,
            plot_trend,
            plot_volatility,
            plot_drawdown,
        )

        for function in functions:

            path = function(data, staging)

            image = mpimg.imread(path)

            assert image.ndim == 3
            assert image.shape[1] == 4800
            assert image.shape[0] in (2400, 2700)

            print(
                f"{path.name}: "
                f"{image.shape[1]}x{image.shape[0]} "
                f"| {path.stat().st_size:,} bytes"
            )

            print("SHA256:", sha256(path))

            del image

        assert {
            path.name for path in staging.iterdir()
        } == set(CHARTS)

        verify_dashboard_inputs(data)

        if output.exists():

            raise FileExistsError(output)

        staging.rename(output)

    assert len(list(output.glob("*.png"))) == 4

    verify_dashboard_inputs(data)

    print("\n===== FINAL VALIDATION =====")

    print("Charts generated: 4")
    print("PNG resolution: PASS")
    print("Historical indicators preserved: PASS")
    print("Frozen input integrity: PASS")
    print("Statistical archive integrity: PASS")
    print("Protocol integrity: PASS")

    print("Historical bootstrap repeated: NO")
    print("Model retraining: NO")
    print("Final holdout accessed: NO")

    print(
        "STATUS: BUILD 012 K.2 "
        "MARKET REGIME CHARTS GENERATED"
    )


if __name__ == "__main__":

    main()
