"""Statistical robustness dashboard for EXP005.

ATR Quant ML - BUILD 012 K.7.
AlgoTradingResearch.

Read-only visualization of frozen statistical archives.
No bootstrap reexecution or independent confirmation.
"""

import hashlib
import tempfile

from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image

from exp005_dashboard_style import (
    new_figure,
    save_chart,
)

from exp005_dashboard_data import (
    load_dashboard_inputs,
    verify_dashboard_inputs,
)

import matplotlib.pyplot as plt


OUTPUT = Path(
    "artifacts/market_regimes/EXP005/dashboard"
)

CHARTS = (
    "20_bootstrap_confidence_intervals.png",
    "21_statistical_significance.png",
    "22_leave_one_fold_out_stability.png",
)

DIMENSIONS = (
    (5400, 3300),
    (4800, 3300),
    (5400, 3600),
)

BENCHMARKS = (
    "exp003_baseline",
    "buy_and_hold",
    "passive_25",
    "passive_50",
    "passive_75",
    "exposure_matched",
    "volatility_matched",
    "walk_forward_ex_ante",
)

LABELS = (
    "EXP003",
    "Buy & Hold",
    "Passive 25%",
    "Passive 50%",
    "Passive 75%",
    "Exposure matched",
    "Volatility matched",
    "Walk-forward ex ante",
)

METRICS = (
    "annualized_mean_return_delta",
    "conditional_sharpe_delta",
    "mean_daily_log_return_delta",
)

FOCUS = "bear|medium|stress"

CONFIGURATIONS = (
    ("moving", 21),
    ("moving", 63),
    ("moving", 126),
    ("stationary", 21),
    ("stationary", 63),
    ("stationary", 126),
)

CONFIG_LABELS = (
    "Moving 21",
    "Moving 63",
    "Moving 126",
    "Stationary 21",
    "Stationary 63*",
    "Stationary 126",
)


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def count_true(series):

    return int(
        series.astype("string")
        .str.lower()
        .eq("true")
        .sum()
    )


def focus_rows(frame):

    return frame.loc[
        frame["dimension"].eq("composite_regime")
        & frame["regime"].eq(FOCUS)
    ].copy()


def benchmark_order(frame):

    assert len(frame) == 8

    assert not frame["benchmark"].duplicated().any()

    assert set(frame["benchmark"]) == set(BENCHMARKS)

    return (
        frame.set_index("benchmark")
        .loc[list(BENCHMARKS)]
    )


def statistical_tables(data):

    tables = data.statistical_tables

    primary = tables["primary_hypothesis_tests"].copy()
    tests = tables["hypothesis_tests"].copy()
    summary = tables["configuration_summary"].copy()
    stability = tables["leave_one_fold_out"].copy()
    contributions = tables["fold_contributions"].copy()

    assert len(primary) == 528
    assert len(tests) == 3168
    assert len(summary) == 6
    assert len(stability) == 2112
    assert len(contributions) == 792

    assert set(primary["method"]) == {"stationary"}
    assert set(primary["block_size"]) == {63}

    assert primary["conclusion"].value_counts().to_dict() == {
        "inconclusive": 415,
        "not_testable": 113,
    }

    assert tests["conclusion"].value_counts().to_dict() == {
        "inconclusive": 2461,
        "not_testable": 707,
    }

    assert summary["rejected"].sum() == 0

    assert primary.loc[
        primary["conclusion"].eq("inconclusive"),
        "p_value_holm",
    ].eq(1.0).all()

    assert count_true(
        stability["statistics_defined"]
    ) == 2071

    assert count_true(
        stability["minimum_sample_met"]
    ) == 1968

    assert count_true(
        stability["sign_preserved"]
    ) == 1734

    assert count_true(
        stability["formal_inference"]
    ) == 0

    focus = focus_rows(primary)

    assert len(focus) == 24

    assert focus["conclusion"].value_counts().to_dict() == {
        "inconclusive": 16,
        "not_testable": 8,
    }

    sharpe = focus.loc[
        focus["metric"].eq(METRICS[1])
    ]

    assert sharpe["invalid_replications"].eq(1081).all()

    assert sharpe[
        ["ci_lower", "ci_upper", "p_value", "p_value_holm"]
    ].isna().all().all()

    return primary, tests, summary, stability, contributions


def forest_panel(
    ax,
    frame,
    title,
    xlabel,
    theme,
    scale=1.0,
):

    frame = benchmark_order(frame)

    observed = frame["observed"].to_numpy(
        dtype=float
    ) * scale

    lower = frame["ci_lower"].to_numpy(
        dtype=float
    ) * scale

    upper = frame["ci_upper"].to_numpy(
        dtype=float
    ) * scale

    y = np.arange(len(frame))

    testable = frame["conclusion"].eq(
        "inconclusive"
    ).to_numpy(dtype=bool)

    ax.axvline(
        0,
        color=theme["muted"],
        linestyle="--",
        linewidth=1.2,
    )

    for i in range(len(frame)):

        if testable[i]:

            assert np.isfinite(
                [observed[i], lower[i], upper[i]]
            ).all()

            ax.hlines(
                y[i],
                lower[i],
                upper[i],
                color=theme["cyan"],
                linewidth=2,
            )

            ax.vlines(
                [lower[i], upper[i]],
                y[i] - 0.10,
                y[i] + 0.10,
                color=theme["cyan"],
                linewidth=1.5,
            )

            ax.scatter(
                observed[i],
                y[i],
                color=theme["cyan"],
                s=42,
                zorder=3,
            )

        else:

            assert np.isnan(lower[i])
            assert np.isnan(upper[i])

            ax.scatter(
                observed[i],
                y[i],
                marker="D",
                facecolors="none",
                edgecolors=theme["orange"],
                linewidths=1.8,
                s=48,
                zorder=3,
            )

    ax.set_yticks(y, LABELS)
    ax.invert_yaxis()

    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)

    ax.grid(axis="y", visible=False)

    if not testable.any():

        ax.text(
            0.98,
            0.03,
            "Observed only - inference unavailable",
            transform=ax.transAxes,
            ha="right",
            fontsize=9,
            color=theme["orange"],
        )


def chart20(data, primary, destination):

    config = data.configuration
    theme = config["theme"]

    fig = new_figure(
        "Regime-Conditioned Bootstrap Confidence Intervals",
        "EXP004 minus benchmark | Primary stationary bootstrap "
        "| Mean block 63 | 50,000 replications",
        config,
        width=18,
        height=11,
    )

    axes = fig.subplots(2, 2)

    fig.subplots_adjust(
        left=0.16,
        right=0.96,
        bottom=0.14,
        top=0.83,
        wspace=0.48,
        hspace=0.48,
    )

    bear = primary.loc[
        primary["dimension"].eq("trend_regime")
        & primary["regime"].eq("bear")
        & primary["metric"].eq(METRICS[1])
    ]

    focus = focus_rows(primary)

    forest_panel(
        axes[0, 0],
        bear,
        "A. Bear regime - Sharpe difference",
        "Conditional Sharpe delta",
        theme,
    )

    forest_panel(
        axes[0, 1],
        focus.loc[focus["metric"].eq(METRICS[1])],
        "B. Focus regime - Sharpe difference",
        "Observed Sharpe delta (not testable)",
        theme,
    )

    forest_panel(
        axes[1, 0],
        focus.loc[focus["metric"].eq(METRICS[0])],
        "C. Focus regime - annualized mean return",
        "Annualized mean return delta (percentage points)",
        theme,
        scale=100,
    )

    forest_panel(
        axes[1, 1],
        focus.loc[focus["metric"].eq(METRICS[2])],
        "D. Focus regime - mean daily log return",
        "Mean daily log return delta (basis points)",
        theme,
        scale=10000,
    )

    fig.text(
        0.07,
        0.083,
        "Cyan: observed estimate and marginal 95% percentile CI. "
        "Orange hollow diamond: observed estimate only.",
        fontsize=10,
        color=theme["muted"],
    )

    fig.text(
        0.07,
        0.062,
        "Focus: bear | medium | stress (post-hoc). "
        "All eight focus Sharpe tests have 1,081 invalid replications. "
        "No Holm-adjusted rejection.",
        fontsize=10,
        color=theme["orange"],
    )

    return save_chart(fig, destination, config)


def chart21(data, primary, tests, summary, destination):

    config = data.configuration
    theme = config["theme"]

    ordered = (
        summary.set_index(["method", "block_size"])
        .loc[list(CONFIGURATIONS)]
    )

    fig = new_figure(
        "Statistical Significance and Multiple Testing",
        "528 hypotheses per configuration | Six configurations "
        "| Family-wise Holm correction at alpha = 0.05",
        config,
        width=16,
        height=11,
    )

    axes = fig.subplots(2, 2)

    fig.subplots_adjust(
        left=0.09,
        right=0.96,
        bottom=0.15,
        top=0.83,
        wspace=0.32,
        hspace=0.46,
    )

    x = np.arange(6)

    # A. Testability by bootstrap configuration.

    ax = axes[0, 0]

    testable = ordered["testable"].to_numpy(dtype=int)
    unavailable = ordered["not_testable"].to_numpy(dtype=int)

    ax.bar(
        x,
        testable,
        color=theme["cyan"],
        label="Inconclusive",
    )

    ax.bar(
        x,
        unavailable,
        bottom=testable,
        color=theme["orange"],
        label="Not testable",
    )

    for i, (a, b) in enumerate(zip(testable, unavailable)):

        ax.text(
            i, a / 2, str(a),
            ha="center", va="center",
            color=theme["navy"],
            fontweight="bold",
        )

        ax.text(
            i, a + b / 2, str(b),
            ha="center", va="center",
            color=theme["navy"],
            fontweight="bold",
        )

    ax.set_ylim(0, 600)
    ax.set_xticks(x, CONFIG_LABELS, rotation=25, ha="right")
    ax.set_ylabel("Hypotheses")
    ax.set_title("A. Testability across configurations", loc="left")
    ax.legend(loc="upper center", ncol=2, fontsize=9)

    # B. Minimum p-values across configurations.

    ax = axes[0, 1]

    ax.plot(
        x,
        ordered["minimum_raw_p_value"].to_numpy(dtype=float),
        marker="o",
        color=theme["cyan"],
        label="Minimum raw p",
    )

    ax.plot(
        x,
        ordered["minimum_holm_p_value"].to_numpy(dtype=float),
        marker="s",
        color=theme["orange"],
        label="Minimum Holm-adjusted p",
    )

    ax.axhline(
        0.05,
        color=theme["red"],
        linestyle="--",
        label="Alpha = 0.05",
    )

    ax.set_yscale("log")
    ax.set_ylim(0.0003, 1.5)
    ax.set_xticks(x, CONFIG_LABELS, rotation=25, ha="right")
    ax.set_ylabel("p-value (log scale)")
    ax.set_title("B. Minimum p-values", loc="left")
    ax.legend(fontsize=9)

    # C. Primary configuration testability by metric.

    ax = axes[1, 0]

    metric_labels = (
        "Annualized mean return",
        "Conditional Sharpe",
        "Mean daily log return",
    )

    for i, metric in enumerate(METRICS):

        group = primary.loc[primary["metric"].eq(metric)]

        a = int(group["conclusion"].eq("inconclusive").sum())
        b = int(group["conclusion"].eq("not_testable").sum())

        assert a + b == 176

        ax.barh(i, a, color=theme["cyan"])

        ax.barh(
            i, b,
            left=a,
            color=theme["orange"],
        )

        ax.text(
            a / 2, i, str(a),
            ha="center", va="center",
            color=theme["navy"],
            fontweight="bold",
        )

        ax.text(
            a + b / 2, i, str(b),
            ha="center", va="center",
            color=theme["navy"],
            fontweight="bold",
        )

    ax.set_yticks(
        np.arange(3),
        metric_labels,
        fontsize=9,
    )

    ax.invert_yaxis()
    ax.set_xlim(0, 185)
    ax.set_xlabel("Hypotheses")
    ax.set_title("C. Primary testability by metric", loc="left")

    # D. Focus Sharpe invalid replications.

    ax = axes[1, 1]

    focus = focus_rows(tests)

    focus = focus.loc[
        focus["metric"].eq(METRICS[1])
    ]

    invalid = []

    for method, block in CONFIGURATIONS:

        group = focus.loc[
            focus["method"].eq(method)
            & focus["block_size"].eq(block)
        ]

        assert len(group) == 8
        assert group["invalid_replications"].nunique() == 1

        invalid.append(
            int(group["invalid_replications"].iloc[0])
        )

    assert invalid == [221, 1021, 1408, 275, 1081, 1782]

    colors = [
        theme["cyan"] if i == 4 else theme["orange"]
        for i in range(6)
    ]

    bars = ax.bar(x, invalid, color=colors)

    ax.bar_label(
        bars,
        labels=[
            f"{v:,}\n({v / 500:.2f}%)"
            for v in invalid
        ],
        padding=4,
        fontsize=9,
    )

    ax.set_ylim(0, 2250)
    ax.set_xticks(x, CONFIG_LABELS, rotation=25, ha="right")
    ax.set_ylabel("Invalid replications per comparison")
    ax.set_title("D. Focus Sharpe inference failures", loc="left")

    fig.text(
        0.07,
        0.085,
        "* Primary configuration: stationary bootstrap, "
        "mean block 63. Non-testable hypotheses retain their "
        "place in the 528-hypothesis Holm family.",
        fontsize=10,
        color=theme["muted"],
    )

    fig.text(
        0.07,
        0.063,
        "2,461 inconclusive + 707 not testable = "
        "3,168 evaluations. Zero Holm-adjusted rejections. "
        "No equivalence established.",
        fontsize=10,
        color=theme["orange"],
    )

    return save_chart(fig, destination, config)


def chart22(data, stability, contributions, destination):

    config = data.configuration
    theme = config["theme"]

    fig = new_figure(
        "Leave-One-Fold-Out Stability",
        "Descriptive temporal sensitivity | Validation folds 2-5 "
        "| No formal inference or independent confirmation",
        config,
        width=18,
        height=12,
    )

    axes = fig.subplots(2, 2)

    fig.subplots_adjust(
        left=0.12,
        right=0.96,
        bottom=0.13,
        top=0.83,
        wspace=0.34,
        hspace=0.40,
    )

    # A. Sign preservation among defined statistics.

    ax = axes[0, 0]

    dimensions = (
        "trend_regime",
        "volatility_regime",
        "drawdown_regime",
        "composite_regime",
    )

    dimension_labels = (
        "Trend",
        "Volatility",
        "Drawdown",
        "Composite",
    )

    for i, dimension in enumerate(dimensions):

        group = stability.loc[
            stability["dimension"].eq(dimension)
        ]

        defined = count_true(group["statistics_defined"])
        preserved = count_true(group["sign_preserved"])

        rate = 100 * preserved / defined

        ax.barh(
            i,
            rate,
            color=theme["cyan"],
        )

        ax.barh(
            i,
            100 - rate,
            left=rate,
            color=theme["grid"],
        )

        ax.text(
            rate / 2,
            i,
            f"{preserved}/{defined} ({rate:.1f}%)",
            ha="center",
            va="center",
            color=theme["navy"],
            fontweight="bold",
        )

    ax.set_yticks(np.arange(4), dimension_labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Sign preserved among defined statistics (%)")
    ax.set_title("A. Directional stability", loc="left")

    # B. Focus Sharpe deltas after excluding each fold.

    ax = axes[0, 1]

    focus = focus_rows(stability)

    focus_sharpe = focus.loc[
        focus["metric"].eq(METRICS[1])
    ]

    folds = (2, 3, 4, 5)

    matrix = np.full((8, 5), np.nan)

    pooled = benchmark_order(
        focus_sharpe.loc[
            focus_sharpe["excluded_fold"].eq(2)
        ]
    )

    matrix[:, 0] = pooled["pooled_delta"].to_numpy(
        dtype=float
    )

    retained = []

    for j, fold in enumerate(folds, start=1):

        group = benchmark_order(
            focus_sharpe.loc[
                focus_sharpe["excluded_fold"].eq(fold)
            ]
        )

        matrix[:, j] = group[
            "leave_one_fold_out_delta"
        ].to_numpy(dtype=float)

        assert group["retained_observations"].nunique() == 1

        retained.append(
            int(group["retained_observations"].iloc[0])
        )

    assert retained == [178, 86, 184, 224]
    assert np.isnan(matrix[:, 3]).all()

    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad(theme["grid"])

    limit = float(np.nanmax(np.abs(matrix)))

    image = ax.imshow(
        np.ma.masked_invalid(matrix),
        cmap=cmap,
        vmin=-limit,
        vmax=limit,
        aspect="auto",
    )

    for i in range(8):

        for j in range(5):

            value = matrix[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}" if np.isfinite(value) else "N/A",
                ha="center",
                va="center",
                fontsize=9,
                color=(
                    theme["navy"]
                    if np.isfinite(value)
                    else theme["white"]
                ),
            )

    ax.set_yticks(np.arange(8), LABELS, fontsize=9)

    ax.set_xticks(
        np.arange(5),
        [
            "Pooled\nn=224",
            "Excl. F2\nn=178",
            "Excl. F3*\nn=86",
            "Excl. F4\nn=184",
            "Excl. F5\nn=224",
        ],
        fontsize=9,
    )

    ax.grid(False)

    ax.set_title(
        "B. Focus regime - LOFO Sharpe delta",
        loc="left",
    )

    fig.colorbar(
        image,
        ax=ax,
        fraction=0.035,
        pad=0.03,
    )

    # C. Focus observations and invested days.

    ax = axes[1, 0]

    contribution = focus_rows(contributions)

    contribution = contribution.loc[
        contribution["strategy"].eq("exp004")
    ].set_index("fold").loc[list(folds)]

    observations = contribution[
        "observations"
    ].to_numpy(dtype=int)

    invested = contribution[
        "invested_days"
    ].to_numpy(dtype=int)

    assert observations.tolist() == [46, 138, 40, 0]
    assert invested.tolist() == [0, 0, 31, 0]

    x = np.arange(4)

    ax.bar(
        x,
        invested,
        color=theme["green"],
        label="Invested days",
    )

    ax.bar(
        x,
        observations - invested,
        bottom=invested,
        color=theme["muted"],
        label="Non-invested days",
    )

    for i, (n, v) in enumerate(zip(observations, invested)):

        ax.text(
            i,
            n + 4,
            f"{v}/{n}",
            ha="center",
            fontsize=11,
        )

    ax.set_ylim(0, 170)
    ax.set_xticks(x, [f"Fold {f}" for f in folds])
    ax.set_ylabel("Observations")
    ax.set_title("C. Focus regime - investment concentration", loc="left")
    ax.legend(fontsize=9)

    # D. Focus net log return contribution.

    ax = axes[1, 1]

    log_returns = contribution[
        "net_log_return"
    ].to_numpy(dtype=float)

    np.testing.assert_allclose(
        log_returns[[0, 1, 3]],
        0,
        rtol=0,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        log_returns.sum(),
        0.085993,
        rtol=0,
        atol=1e-6,
    )

    bars = ax.bar(
        x,
        log_returns,
        color=[
            theme["muted"],
            theme["muted"],
            theme["green"],
            theme["muted"],
        ],
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.6f}" for v in log_returns],
        padding=5,
        fontsize=11,
    )

    ax.set_ylim(0, 0.105)
    ax.set_xticks(x, [f"Fold {f}" for f in folds])
    ax.set_ylabel("Net log return contribution")
    ax.set_title("D. Focus regime - net log return", loc="left")

    ax.text(
        0.04,
        0.93,
        "100% of focus net log return originates in Fold 4",
        transform=ax.transAxes,
        fontsize=10,
        color=theme["orange"],
    )

    fig.text(
        0.07,
        0.083,
        "LOFO: 2,112 evaluations; 2,071 defined; "
        "1,968 meet minimum sample; 1,734 preserve sign. "
        "These counts are not mutually exclusive.",
        fontsize=10,
        color=theme["muted"],
    )

    fig.text(
        0.07,
        0.061,
        "* Excluding Fold 3 leaves fewer than 100 observations. "
        "Excluding Fold 4 makes all eight focus Sharpe deltas "
        "undefined. Focus is post-hoc.",
        fontsize=10,
        color=theme["orange"],
    )

    return save_chart(fig, destination, config)


def validate_png(path, dimensions):

    with Image.open(path) as image:

        assert image.format == "PNG", path.name

        assert image.size == dimensions, (
            path.name,
            image.size,
            dimensions,
        )

        dpi = image.info.get("dpi")

        assert dpi is not None

        assert all(
            abs(value - 300) < 0.1
            for value in dpi
        )

        image.verify()


def main():

    print("ATR QUANT ML | BUILD 012 K.7.2")
    print("STATISTICAL ROBUSTNESS CHART GENERATOR")

    data = load_dashboard_inputs()

    verify_dashboard_inputs(data)

    (
        primary,
        tests,
        summary,
        stability,
        contributions,
    ) = statistical_tables(data)

    print("Statistical table validation: PASS")

    existing = sorted(OUTPUT.glob("*.png"))

    assert len(existing) == 19

    assert [
        int(path.name.split("_", 1)[0])
        for path in existing
    ] == list(range(1, 20))

    previous_hashes = {
        path.name: sha256(path)
        for path in existing
    }

    for name in CHARTS:

        assert not (OUTPUT / name).exists()

    published = []

    try:

        with tempfile.TemporaryDirectory(
            prefix=".exp005_k7_",
            dir=OUTPUT.parent,
        ) as directory:

            staging = Path(directory)

            chart20(
                data,
                primary,
                staging / CHARTS[0],
            )

            chart21(
                data,
                primary,
                tests,
                summary,
                staging / CHARTS[1],
            )

            chart22(
                data,
                stability,
                contributions,
                staging / CHARTS[2],
            )

            for name, dimensions in zip(
                CHARTS,
                DIMENSIONS,
            ):

                validate_png(
                    staging / name,
                    dimensions,
                )

                print(
                    name,
                    dimensions,
                    "300 DPI PASS",
                )

            verify_dashboard_inputs(data)

            for name, digest in previous_hashes.items():

                assert sha256(OUTPUT / name) == digest

            for name in CHARTS:

                destination = OUTPUT / name

                # Exclusive creation prevents overwriting.
                with destination.open("xb") as stream:

                    published.append(destination)

                    stream.write(
                        (staging / name).read_bytes()
                    )

                assert sha256(destination) == sha256(
                    staging / name
                )

            assert len(list(OUTPUT.glob("*.png"))) == 22

            verify_dashboard_inputs(data)

            for name, digest in previous_hashes.items():

                assert sha256(OUTPUT / name) == digest

    except BaseException:

        for path in published:

            path.unlink(missing_ok=True)

        raise

    finally:

        plt.close("all")

    print()
    print("===== FINAL VALIDATION =====")
    print("Statistical tables: PASS")
    print("Primary hypotheses: 528")
    print("Statistical evaluations: 3168")
    print("LOFO evaluations: 2112")
    print("Previous 19 chart hashes: PASS")
    print("New PNG integrity: PASS")
    print("Exact dimensions: PASS")
    print("DPI verification: PASS")
    print("Frozen input integrity: PASS")
    print("New charts generated: 3")
    print("Dashboard charts: 22 / 24")
    print("Model retraining: NO")
    print("Strategy recalculation: NO")
    print("Bootstrap reexecution: NO")
    print("Portfolio optimization: NO")
    print("Final holdout used: NO")
    print("STATUS: BUILD 012 K.7.2 STATISTICAL CHARTS GENERATED")


if __name__ == "__main__":

    main()
