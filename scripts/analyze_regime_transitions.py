"""Historical market regime transition diagnostic.

ATR Quant ML
BUILD 012 - EXP005
AlgoTradingResearch.com
"""

from itertools import product
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import yaml

from atr_quant_ml.regimes.classification import (
    build_causal_market_frame,
)
from atr_quant_ml.regimes.trend import (
    classify_trend_regime,
)
from atr_quant_ml.regimes.volatility import (
    classify_volatility_regime,
)
from atr_quant_ml.regimes.drawdown import (
    classify_drawdown_regime,
)
from atr_quant_ml.regimes.transitions import (
    transition_matrices,
    extract_regime_episodes,
    summarize_regime_episodes,
    transition_summary,
)


def main():
    print("ATR QUANT ML | BUILD 012 F | EXP005")
    print("HISTORICAL REGIME TRANSITION ANALYSIS")

    config = yaml.safe_load(
        Path("configs/market_regimes_exp005.yaml")
        .read_text(encoding="utf-8")
    )

    settings = config["data"]
    path = Path(settings["reference"])

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    assert digest == settings["expected_sha256"]

    data = pd.read_csv(
        path,
        parse_dates=["Date", "source_date"],
    ).set_index("Date")

    assert len(data) == settings["expected_observations"]
    assert data.index.is_unique
    assert data.index.is_monotonic_increasing

    assert data.index[0] == pd.Timestamp(
        settings["expected_start"]
    )

    assert data.index[-1] == pd.Timestamp(
        settings["expected_end"]
    )

    assert (data["source_date"] < data.index).all()

    assert (
        data["source_date"].iloc[1:].to_numpy()
        == data.index[:-1].to_numpy()
    ).all()

    market = build_causal_market_frame(
        data["asset_return"],
        information_lag=settings["information_lag"],
        initial_index_value=settings["initial_index_value"],
    )

    trend = classify_trend_regime(
        market["market_index"],
        **config["trend"],
    )

    volatility = classify_volatility_regime(
        market["known_return"],
        **config["volatility"],
    )

    drawdown = classify_drawdown_regime(
        market["market_drawdown"],
        **config["drawdown"],
    )

    result = (
        data.join(market)
        .join(trend)
        .join(volatility)
        .join(drawdown)
    )

    validation = result.loc[
        result["fold"].isin(
            config["research"]["validation_folds"]
        )
    ].copy()

    assert len(validation) == 6824

    assert validation["fold"].value_counts().to_dict() == {
        2: 1706,
        3: 1706,
        4: 1706,
        5: 1706,
    }

    assert validation["fold"].is_monotonic_increasing

    assert (
        validation["source_date"].iloc[1:].to_numpy()
        == validation.index[:-1].to_numpy()
    ).all()

    dimensions = {
        "trend_regime": ["bull", "sideways", "bear"],
        "volatility_regime": ["low", "medium", "high"],
        "drawdown_regime": [
            "normal", "correction", "stress"
        ],
    }

    assert not (
        validation[list(dimensions)] == "unknown"
    ).any().any()

    composite_states = [
        "|".join(values)
        for values in product(*dimensions.values())
    ]

    validation["composite_regime"] = (
        validation["trend_regime"]
        + "|"
        + validation["volatility_regime"]
        + "|"
        + validation["drawdown_regime"]
    )

    dimensions["composite_regime"] = composite_states

    print("\n===== DATA INTEGRITY =====")
    print("SHA256: PASS")
    print("Validation observations:", len(validation))
    print("Chronological alignment: PASS")

    overview = []

    for column, states in dimensions.items():
        regimes = validation[column]

        counts, probabilities = transition_matrices(
            regimes, states
        )

        episodes = extract_regime_episodes(
            regimes, states
        )

        durations = summarize_regime_episodes(
            episodes, states
        )

        persistence = transition_summary(
            counts, probabilities
        )

        total = int(counts.to_numpy().sum())

        staying = int(
            np.trace(counts.to_numpy())
        )

        changes = total - staying

        assert total == len(validation) - 1
        assert episodes["duration"].sum() == len(validation)
        assert changes == len(episodes) - 1

        valid_rows = counts.sum(axis=1) > 0

        assert np.allclose(
            probabilities.loc[valid_rows].sum(axis=1),
            1.0,
        )

        print(f"\n===== {column.upper()} =====")

        if column != "composite_regime":
            print("\nTRANSITION COUNTS:")
            print(counts.to_string())

            print("\nTRANSITION PROBABILITIES (%):")
            print(
                probabilities.mul(100)
                .round(2).to_string()
            )

        print("\nPERSISTENCE:")
        print(persistence.round(6).to_string())

        print("\nEPISODE STATISTICS:")
        print(durations.round(4).to_string())

        print("\nLONGEST OBSERVED EPISODES:")
        print(
            episodes.sort_values(
                "duration", ascending=False
            ).head(5).to_string(index=False)
        )

        print("\nWITHIN-FOLD TRANSITIONS:")

        fold_rows = []

        for fold, group in validation.groupby("fold"):
            fold_counts, fold_probabilities = (
                transition_matrices(
                    group[column], states
                )
            )

            fold_total = int(
                fold_counts.to_numpy().sum()
            )

            fold_staying = int(
                np.trace(fold_counts.to_numpy())
            )

            assert fold_total == len(group) - 1

            fold_rows.append({
                "fold": fold,
                "observations": len(group),
                "transitions": fold_total,
                "changes": fold_total - fold_staying,
                "persistence": (
                    fold_staying / fold_total
                ),
            })

            if column != "composite_regime":
                print(f"\nFold {fold} probabilities (%):")

                print(
                    fold_probabilities.mul(100)
                    .round(2).to_string()
                )

        print("\nFOLD SUMMARY:")
        print(
            pd.DataFrame(fold_rows)
            .round(6).to_string(index=False)
        )

        segmented_counts, _ = transition_matrices(
            regimes,
            states,
            segments=validation["fold"],
        )

        assert segmented_counts.to_numpy().sum() == 6820

        overview.append({
            "dimension": column,
            "theoretical_states": len(states),
            "observed_states": regimes.nunique(),
            "transitions": total,
            "self_transitions": staying,
            "changes": changes,
            "episodes": len(episodes),
            "complete_episodes": int(
                episodes["complete"].sum()
            ),
            "persistence": staying / total,
            "change_rate": changes / total,
            "mean_observed_duration": (
                episodes["duration"].mean()
            ),
            "median_observed_duration": (
                episodes["duration"].median()
            ),
            "max_observed_duration": (
                episodes["duration"].max()
            ),
        })

        if column == "composite_regime":
            edges = counts.stack().rename("count")
            edges = edges.loc[edges > 0].reset_index()

            edges = edges.loc[
                edges["from_regime"]
                != edges["to_regime"]
            ]

            print("\nTOP 20 COMPOSITE REGIME CHANGES:")
            print(
                edges.sort_values(
                    "count", ascending=False
                ).head(20).to_string(index=False)
            )

    print("\n===== CONSOLIDATED TRANSITION OVERVIEW =====")

    print(
        pd.DataFrame(overview)
        .round(6).to_string(index=False)
    )

    assert hashlib.sha256(
        path.read_bytes()
    ).hexdigest() == digest

    print("\nSource integrity: PASS")
    print("Model retraining: NO")
    print("Final holdout used: NO")
    print("Portfolio optimization: NO")

    print(
        "\nSTATUS: BUILD 012 F "
        "HISTORICAL DIAGNOSTIC PASSED"
    )


if __name__ == "__main__":
    main()
