"""Regression tests for EXP005 Holm correction."""

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.regimes.multiple_testing import (
    adjust_regime_hypotheses,
)


def make_family(replications=50000):

    n = 528

    raw = np.full(n, 0.5)

    raw[0] = 1 / (replications + 1)
    raw[1] = 2 / (replications + 1)
    raw[-1] = np.nan

    observed = np.full(n, 0.1)
    observed[1] = -0.1
    observed[-1] = np.nan

    return pd.DataFrame({
        "method": "stationary",
        "block_size": 63,
        "dimension": "synthetic",
        "regime": [f"regime_{i}" for i in range(n)],
        "strategy": "exp004",
        "benchmark": "benchmark",
        "metric": "conditional_sharpe_delta",
        "observed": observed,
        "p_value": raw,
        "testable": np.isfinite(raw),
    })


def independent_holm(values):

    values = np.asarray(values, dtype=float)

    order = np.argsort(values)

    ranked = values[order]

    adjusted = np.maximum.accumulate(
        ranked * np.arange(len(values), 0, -1)
    )

    result = np.empty_like(values)

    result[order] = np.minimum(adjusted, 1)

    return result


@pytest.mark.parametrize("replications,expected", [
    (10000, 0),
    (50000, 2),
])
def test_monte_carlo_resolution(
    replications,
    expected,
):

    result = adjust_regime_hypotheses(
        make_family(replications)
    )

    assert result["reject_null"].sum() == expected


def test_independent_holm():

    frame = make_family()

    result = adjust_regime_hypotheses(frame)

    expected = independent_holm(
        frame["p_value"].fillna(1)
    )

    valid = frame["testable"].to_numpy()

    np.testing.assert_allclose(
        result.loc[valid, "p_value_holm"],
        expected[valid],
        atol=1e-12,
        rtol=0,
    )


def test_conclusions():

    result = adjust_regime_hypotheses(
        make_family()
    )

    assert result.loc[0, "conclusion"] == "outperformance"
    assert result.loc[1, "conclusion"] == "underperformance"
    assert result.loc[2, "conclusion"] == "inconclusive"
    assert result.loc[527, "conclusion"] == "not_testable"


def test_untestable_preservation():

    result = adjust_regime_hypotheses(
        make_family()
    )

    row = result.iloc[-1]

    assert len(result) == 528
    assert row["family_size"] == 528
    assert row["holm_input_p_value"] == 1

    assert np.isnan(row["p_value"])
    assert np.isnan(row["p_value_holm"])
    assert pd.isna(row["reject_null"])


def test_separate_families():

    primary = make_family()

    secondary = primary.copy()
    secondary["method"] = "moving"
    secondary["block_size"] = 21

    result = adjust_regime_hypotheses(
        pd.concat(
            [primary, secondary],
            ignore_index=True,
        )
    )

    assert len(result) == 1056
    assert result["primary_configuration"].sum() == 528
    assert result["reject_null"].sum() == 4

    np.testing.assert_allclose(
        result.iloc[:528]["p_value_holm"],
        result.iloc[528:]["p_value_holm"],
        equal_nan=True,
    )


def test_incomplete_family():

    with pytest.raises(ValueError):

        adjust_regime_hypotheses(
            make_family().iloc[:-1]
        )


def test_duplicate_hypothesis():

    frame = make_family()

    frame.loc[1, "regime"] = frame.loc[0, "regime"]

    with pytest.raises(ValueError):
        adjust_regime_hypotheses(frame)


def test_family_universe_mismatch():

    primary = make_family()

    secondary = primary.copy()
    secondary["method"] = "moving"
    secondary["regime"] = (
        "other_" + secondary["regime"]
    )

    with pytest.raises(ValueError):

        adjust_regime_hypotheses(
            pd.concat(
                [primary, secondary],
                ignore_index=True,
            )
        )


@pytest.mark.parametrize("invalid", [
    -0.01,
    1.01,
    np.nan,
    np.inf,
])
def test_invalid_p_value(invalid):

    frame = make_family()

    frame.loc[0, "p_value"] = invalid

    with pytest.raises(ValueError):
        adjust_regime_hypotheses(frame)


def test_untestable_raw_p_value_rejected():

    frame = make_family()

    frame.loc[527, "p_value"] = 0.5

    with pytest.raises(ValueError):
        adjust_regime_hypotheses(frame)


def test_all_untestable():

    frame = make_family()

    frame["testable"] = False
    frame["p_value"] = np.nan

    result = adjust_regime_hypotheses(frame)

    assert len(result) == 528
    assert result["reject_null"].isna().all()
    assert result["p_value_holm"].isna().all()
    assert (result["holm_input_p_value"] == 1).all()


def test_input_immutability():

    frame = make_family()

    original = frame.copy(deep=True)

    adjust_regime_hypotheses(frame)

    pd.testing.assert_frame_equal(
        frame,
        original,
    )
