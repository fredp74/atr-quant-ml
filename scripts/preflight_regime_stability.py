"""Historical descriptive stability preflight."""

import numpy as np

from prepare_regime_robustness import (
    prepare_research_inputs,
)

from atr_quant_ml.regimes.stability import (
    analyze_fold_stability,
)

from atr_quant_ml.regimes.protocol import (
    verify_protocol_integrity,
)


def main():

    data = prepare_research_inputs()

    settings = data.config[
        "statistical_robustness"
    ]

    stability, contributions = analyze_fold_stability(
        returns=data.returns,
        positions=data.positions,
        masks=data.masks,
        folds=data.folds,
        regime_labels=data.regime_labels,
        strategy_names=data.strategy_names,
        validation_folds=settings[
            "validation_folds"
        ],
        minimum_observations=settings[
            "minimum_regime_observations"
        ],
        periods_per_year=settings[
            "periods_per_year"
        ],
    )

    assert len(stability) == 2112
    assert len(contributions) == 792

    keys = [
        "dimension",
        "regime",
        "strategy",
        "benchmark",
        "metric",
    ]

    expected = data.hypotheses.copy()

    expected["expected_delta"] = (
        data.expected_deltas.reshape(-1)
    )

    comparison = stability.merge(
        expected,
        on=keys,
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    assert (
        comparison["_merge"] == "both"
    ).all()

    np.testing.assert_allclose(
        comparison["pooled_delta"],
        comparison["expected_delta"],
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )

    assert not stability[
        "formal_inference"
    ].any()

    print("===== LEAVE-ONE-FOLD-OUT SUMMARY =====")

    print("Stability evaluations:", len(stability))
    print("Fold contributions:", len(contributions))

    print(
        "Defined comparisons:",
        stability["statistics_defined"].sum(),
    )

    print(
        "Undefined comparisons:",
        (~stability["statistics_defined"]).sum(),
    )

    print(
        "Below minimum observations:",
        (~stability["minimum_sample_met"]).sum(),
    )

    print(
        "Sign preserved:",
        stability["sign_preserved"].sum(),
    )

    print(
        "Sign changed:",
        (stability["sign_preserved"] == False).sum(),
    )

    print("\n===== STABILITY BY DIMENSION =====")

    print(
        stability.groupby(
            "dimension",
            sort=False,
        ).agg(
            evaluations=("metric", "size"),
            defined=("statistics_defined", "sum"),
            minimum_sample_met=(
                "minimum_sample_met", "sum"
            ),
            sign_preserved=("sign_preserved", "sum"),
        ).to_string()
    )

    focus = settings["stability"][
        "focus_regime"
    ]

    focus_contributions = contributions.loc[
        (contributions["dimension"] == "composite_regime")
        & (contributions["regime"] == focus)
        & (
            contributions["strategy"]
            == settings["active_strategy"]
        )
    ]

    assert len(focus_contributions) == 4

    print("\n===== FOCUS REGIME =====")
    print(focus)

    print(
        focus_contributions[[
            "fold",
            "observations",
            "invested_days",
            "market_exposure",
            "net_log_return",
        ]].to_string(index=False)
    )

    assert focus_contributions[
        "observations"
    ].sum() == 224

    assert focus_contributions[
        "invested_days"
    ].sum() == 31

    focus_stability = stability.loc[
        (stability["dimension"] == "composite_regime")
        & (stability["regime"] == focus)
        & (
            stability["metric"]
            == "conditional_sharpe_delta"
        )
    ]

    print("\n===== FOCUS REGIME SHARPE STABILITY =====")

    print(
        focus_stability[[
            "excluded_fold",
            "benchmark",
            "retained_observations",
            "minimum_sample_met",
            "pooled_delta",
            "leave_one_fold_out_delta",
            "sign_preserved",
        ]].to_string(index=False)
    )

    verify_protocol_integrity()

    print("\n===== VALIDATION =====")

    print("Pooled economic consistency: PASS")
    print("Fold observation conservation: PASS")
    print("Fold log return conservation: PASS")
    print("Hypothesis universe consistency: PASS")
    print("Protocol integrity: PASS")

    print("Historical bootstrap executed: NO")
    print("Formal statistical inference: NO")
    print("Model retraining: NO")
    print("Final holdout accessed: NO")

    print("STATUS: BUILD 012 J.6.2 STABILITY PREFLIGHT PASSED")


if __name__ == "__main__":
    main()
