"""Shared scientific plotting style for EXP005.

ATR Quant ML - BUILD 012 K.1.
AlgoTradingResearch.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from exp005_dashboard_data import (
    load_dashboard_config,
)


def apply_theme(configuration=None):

    if configuration is None:
        configuration = load_dashboard_config()

    theme = configuration["theme"]
    rendering = configuration["rendering"]

    plt.rcParams.update({
        "figure.facecolor": theme["navy"],
        "axes.facecolor": theme["panel"],
        "axes.edgecolor": theme["grid"],
        "axes.labelcolor": theme["white"],
        "axes.titlecolor": theme["white"],
        "text.color": theme["white"],
        "xtick.color": theme["muted"],
        "ytick.color": theme["muted"],
        "grid.color": theme["grid"],
        "grid.alpha": 0.6,
        "grid.linewidth": 0.7,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": rendering["font_family"],
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.facecolor": theme["panel"],
        "legend.edgecolor": theme["grid"],
        "legend.labelcolor": theme["white"],
        "figure.dpi": 100,
        "savefig.dpi": rendering["dpi"],
        "savefig.facecolor": theme["navy"],
        "savefig.transparent": False,
    })

    return theme


def new_figure(
    title,
    subtitle,
    configuration=None,
    width=None,
    height=None,
):

    if configuration is None:
        configuration = load_dashboard_config()

    theme = apply_theme(configuration)

    rendering = configuration["rendering"]

    fig = plt.figure(
        figsize=(
            width or rendering["figure_width"],
            height or rendering["figure_height"],
        )
    )

    fig.suptitle(
        title,
        x=0.07,
        y=0.96,
        ha="left",
        fontsize=23,
        fontweight="bold",
        color=theme["white"],
    )

    fig.text(
        0.07,
        0.91,
        subtitle,
        fontsize=11,
        color=theme["muted"],
    )

    fig.subplots_adjust(
        left=0.09,
        right=0.96,
        bottom=0.14,
        top=0.83,
    )

    return fig


def add_footer(fig, configuration=None):

    if configuration is None:
        configuration = load_dashboard_config()

    theme = configuration["theme"]
    branding = configuration["branding"]

    fig.text(
        0.07,
        0.035,
        branding["footer"],
        fontsize=8,
        color=theme["muted"],
    )

    fig.text(
        0.96,
        0.035,
        branding["research_notice"],
        fontsize=8,
        ha="right",
        color=theme["muted"],
    )


def save_chart(fig, destination, configuration=None):

    if configuration is None:
        configuration = load_dashboard_config()

    destination = Path(destination)

    if destination.exists():

        raise FileExistsError(
            f"Chart already exists: {destination}"
        )

    if destination.suffix.lower() != ".png":

        raise ValueError(
            "Expected PNG chart destination"
        )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:

        add_footer(fig, configuration)

        fig.savefig(
            destination,
            dpi=configuration["rendering"]["dpi"],
            format="png",
        )

    finally:

        plt.close(fig)

    assert destination.is_file()
    assert destination.stat().st_size > 0

    return destination
