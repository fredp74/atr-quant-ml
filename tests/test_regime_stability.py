"""Regression tests for descriptive fold stability."""

import numpy as np
import pytest

from atr_quant_ml.regimes.stability import (
    conditional_statistics,
    analyze_fold_stability,
)


def test_empty_statistics():

    result = conditional_statistics(
        np.empty((0, 3))
    )

    assert result.shape == (3, 3)
    assert np.isnan(result).all()


@pytest.mark.parametrize("value", [
    0.0,
    0.001,
    -0.001,
])
def test_constant_sharpe(value):

    values = np.full(
        (20, 2),
        value,
    )

    result = conditional_statistics(values)

    assert np.isnan(result[:, 1]).all()

    np.testing.assert_allclose(
        result[:, 0],
        value * 252,
    )


def test_independent_statistics():

    rng = np.random.default_rng(42)

    values = rng.normal(
        0.0003,
        0.01,
        size=(100, 3),
    )

    result = conditional_statistics(values)

    np.testing.assert_allclose(
        result[:, 0],
        values.mean(axis=0) * 252,
    )

    np.testing.assert_allclose(
        result[:, 1],
        (
            values.mean(axis=0)
            / values.std(axis=0, ddof=0)
            * np.sqrt(252)
        ),
    )

    np.testing.assert_allclose(
        result[:, 2],
        np.log1p(values).mean(axis=0),
    )


def test_leave_one_fold_out():

    rng = np.random.default_rng(42)

    returns = rng.normal(
        0.0003,
        0.01,
        size=(120, 3),
    )

    positions = np.full(
        (120, 3),
        0.5,
    )

    folds = np.repeat(
        [2, 3, 4, 5],
        30,
    )

    masks = np.column_stack([
        np.ones(120, dtype=bool),
        folds == 4,
    ])

    stability, contributions = analyze_fold_stability(
        returns=returns,
        positions=positions,
        masks=masks,
        folds=folds,
        regime_labels=[
            ("synthetic", "all"),
            ("synthetic", "fold_four"),
        ],
        strategy_names=[
            "active",
            "benchmark_a",
            "benchmark_b",
        ],
        minimum_observations=20,
    )

    assert len(stability) == 48
    assert len(contributions) == 24

    empty = stability.loc[
        (stability["regime"] == "fold_four")
        & (stability["excluded_fold"] == 4)
    ]

    assert len(empty) == 6

    assert (
        empty["retained_observations"] == 0
    ).all()

    assert not empty["statistics_defined"].any()

    assert empty[
        "leave_one_fold_out_delta"
    ].isna().all()

    assert empty["sign_preserved"].isna().all()

    assert not stability["formal_inference"].any()

    for fold in [2, 3, 4, 5]:

        retained = returns[folds != fold]

        expected = (
            conditional_statistics(retained)[0]
            - conditional_statistics(retained)[1]
        )

        actual = stability.loc[
            (stability["regime"] == "all")
            & (stability["excluded_fold"] == fold)
            & (stability["benchmark"] == "benchmark_a"),
            "leave_one_fold_out_delta",
        ].to_numpy()

        np.testing.assert_allclose(
            actual,
            expected,
        )


@pytest.mark.parametrize("invalid", [
    np.nan,
    np.inf,
    -1.0,
])
def test_invalid_returns(invalid):

    values = np.zeros((10, 2))

    values[0, 0] = invalid

    with pytest.raises(ValueError):
        conditional_statistics(values)
