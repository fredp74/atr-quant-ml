"""Regression tests for paired statistical inference."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from atr_quant_ml.regimes.simulation import (
    RegimeBootstrapDistribution,
)

from atr_quant_ml.regimes.inference import (
    summarize_regime_distribution,
)


LABELS = [
    ("trend_regime", "bull"),
    ("trend_regime", "bear"),
]

BENCHMARKS = ["benchmark_a", "benchmark_b"]


@pytest.fixture
def distribution():

    rng = np.random.default_rng(42)

    observed = np.full(
        (2, 2, 3),
        0.05,
    )

    samples = observed[None] + rng.normal(
        0,
        0.01,
        size=(1000, 2, 2, 3),
    )

    return RegimeBootstrapDistribution(
        observed=observed,
        observed_counts=np.array([60, 60]),
        samples=samples,
        regime_counts=np.tile([60, 60], (1000, 1)),
        method="stationary",
        block_size=63,
        replications=1000,
        seed=42,
        elapsed_seconds=0.0,
    )


def summarize(distribution):

    return summarize_regime_distribution(
        distribution,
        LABELS,
        BENCHMARKS,
    )


def test_complete_hypothesis_table(distribution):

    result = summarize(distribution)

    assert len(result) == 12
    assert result["testable"].all()

    assert not result.duplicated([
        "dimension",
        "regime",
        "benchmark",
        "metric",
    ]).any()


def test_independent_inference(distribution):

    result = summarize(distribution)

    values = distribution.samples[:, 0, 0, 0]
    observed = distribution.observed[0, 0, 0]

    row = result.iloc[0]

    expected_p = (
        np.count_nonzero(
            np.abs(values - observed)
            >= abs(observed)
        ) + 1
    ) / (len(values) + 1)

    np.testing.assert_allclose(
        row["p_value"],
        expected_p,
    )

    np.testing.assert_allclose(
        [row["ci_lower"], row["ci_upper"]],
        np.quantile(values, [0.025, 0.975]),
    )

    np.testing.assert_allclose(
        row["bootstrap_std"],
        values.std(ddof=1),
    )

    np.testing.assert_allclose(
        row["bootstrap_bias"],
        values.mean() - observed,
    )

    np.testing.assert_allclose(
        row["positive_fraction"],
        np.mean(values > 0),
    )


@pytest.mark.parametrize("invalid", [
    np.nan,
    np.inf,
    -np.inf,
])
def test_strict_invalid_policy(distribution, invalid):

    distribution.samples[0, 0, 0, 1] = invalid

    result = summarize(distribution)

    row = result.iloc[1]

    assert not row["testable"]
    assert row["invalid_replications"] == 1
    assert row["inference_status"] == "invalid_replications"

    for column in [
        "p_value",
        "ci_lower",
        "ci_upper",
        "bootstrap_mean",
    ]:
        assert np.isnan(row[column])

    assert pd.isna(row["ci_excludes_zero"])

    assert result["testable"].sum() == 11


def test_undefined_observed(distribution):

    distribution.observed[0, 0, 1] = np.nan

    row = summarize(distribution).iloc[1]

    assert not row["testable"]
    assert row["inference_status"] == "undefined_observed"
    assert np.isnan(row["p_value"])


def test_absent_regime(distribution):

    distribution.regime_counts[0] = [120, 0]

    distribution.samples[0, 1] = np.nan

    result = summarize(distribution)

    bear = result.loc[result["regime"] == "bear"]

    assert not bear["testable"].any()
    assert bear["p_value"].isna().all()
    assert (bear["absent_regime_replications"] == 1).all()


def test_inconsistent_absent_regime(distribution):

    distribution.regime_counts[0] = [120, 0]

    with pytest.raises(ValueError):
        summarize(distribution)


def test_duplicate_benchmarks(distribution):

    with pytest.raises(ValueError):

        summarize_regime_distribution(
            distribution,
            LABELS,
            ["duplicate", "duplicate"],
        )


def test_duplicate_regimes(distribution):

    with pytest.raises(ValueError):

        summarize_regime_distribution(
            distribution,
            [LABELS[0], LABELS[0]],
            BENCHMARKS,
        )


@pytest.mark.parametrize("confidence", [
    0,
    1,
    -0.5,
    np.nan,
])
def test_invalid_confidence(distribution, confidence):

    with pytest.raises(ValueError):

        summarize_regime_distribution(
            distribution,
            LABELS,
            BENCHMARKS,
            confidence_level=confidence,
        )


def test_invalid_sample_shape(distribution):

    invalid = replace(
        distribution,
        samples=distribution.samples[:-1],
    )

    with pytest.raises(ValueError):
        summarize(invalid)


def test_zero_difference(distribution):

    distribution.observed[0, 0, 0] = 0

    distribution.samples[:, 0, 0, 0] = 0

    row = summarize(distribution).iloc[0]

    assert row["testable"]
    assert row["p_value"] == 1
    assert row["ci_lower"] == 0
    assert row["ci_upper"] == 0
    assert row["positive_fraction"] == 0
    assert row["observed_direction"] == "zero"
