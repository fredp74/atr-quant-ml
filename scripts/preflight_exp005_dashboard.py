"""Dashboard architecture and rendering preflight."""

import tempfile

from pathlib import Path

from exp005_dashboard_data import (
    load_dashboard_inputs,
    verify_dashboard_inputs,
)

from exp005_dashboard_style import (
    apply_theme,
    new_figure,
    save_chart,
)

import matplotlib
import matplotlib.image as mpimg


def main():

    print("===== EXP005 DASHBOARD PREFLIGHT =====")

    data = load_dashboard_inputs()

    configuration = data.configuration

    print("\n===== FROZEN INPUTS =====")

    print("Historical sources:", len(data.source_hashes))
    print("Protocol files:", len(data.protocol_hashes))
    print("Statistical files:", len(data.statistical_hashes))
    print("Observations:", len(data.research.market))
    print("Strategies:", len(data.research.strategy_names))
    print("Eligible regimes:", len(data.research.regime_labels))

    print("\n===== STATISTICAL TABLES =====")

    for name, table in data.statistical_tables.items():

        print(f"{name}: {len(table)} rows")

    print("\n===== RENDERING ENVIRONMENT =====")

    print("Matplotlib version:", matplotlib.__version__)
    print("Backend:", matplotlib.get_backend())
    print("DPI:", configuration["rendering"]["dpi"])

    theme = apply_theme(configuration)

    assert matplotlib.get_backend().lower() == "agg"

    output = Path(
        configuration["artifacts"][
            "dashboard_directory"
        ]
    )

    assert not output.exists(), (
        f"Dashboard directory already exists: {output}"
    )

    with tempfile.TemporaryDirectory(
        prefix="exp005_dashboard_"
    ) as temporary:

        destination = Path(temporary) / "preflight.png"

        fig = new_figure(
            title="EXP005 Dashboard Preflight",
            subtitle="Frozen research inputs and rendering validation",
            configuration=configuration,
            width=8,
            height=5,
        )

        ax = fig.add_subplot(111)

        counts = (
            data.research.market["trend_regime"]
            .value_counts()
            .reindex(["bull", "sideways", "bear"])
        )

        assert counts.sum() == 6824

        ax.bar(
            counts.index,
            counts.values,
            color=[
                theme["green"],
                theme["orange"],
                theme["red"],
            ],
        )

        ax.set_ylabel("Historical observations")
        ax.set_title("Trend Regime Distribution")

        save_chart(
            fig,
            destination,
            configuration,
        )

        image = mpimg.imread(destination)

        assert image.shape[:2] == (1500, 2400)

        print("Test chart pixels:", image.shape[:2])
        print("Test chart bytes:", destination.stat().st_size)
        print("PNG rendering: PASS")

    verify_dashboard_inputs(data)

    assert not output.exists()

    print("\n===== FINAL VALIDATION =====")

    print("Dashboard configuration: PASS")
    print("Frozen historical inputs: PASS")
    print("Statistical archive: PASS")
    print("Protocol integrity: PASS")
    print("ATR design system: PASS")
    print("300 DPI rendering: PASS")
    print("Source integrity after rendering: PASS")

    print("Permanent charts created: NO")
    print("Historical bootstrap repeated: NO")
    print("Model retraining: NO")
    print("Final holdout accessed: NO")

    print(
        "STATUS: BUILD 012 K.1 DASHBOARD PREFLIGHT PASSED"
    )


if __name__ == "__main__":

    main()
