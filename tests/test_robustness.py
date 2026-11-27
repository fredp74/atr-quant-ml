import numpy as np
import pytest

from atr_quant_ml.risk.bootstrap import bootstrap_indices
from atr_quant_ml.risk.inference import paired_statistics
from atr_quant_ml.risk.robustness import (
    METRICS,
    batch_statistics,
    bootstrap_distribution,
    summarize_distribution,
    evaluate_pair,
)


def sample_returns():
    rng = np.random.default_rng(42)

    b = rng.normal(0.0003, 0.01, 300)
    s = 0.0001 + 0.5 * b + rng.normal(0, 0.003, 300)

    return s, b


@pytest.mark.parametrize("risk_free_rate", [0.0, 0.04])
def test_vectorized_scalar_equivalence(risk_free_rate):
    s, b = sample_returns()

    actual = batch_statistics(
        s[None, :],
        b[None, :],
        risk_free_rate=risk_free_rate,
    )

    expected = paired_statistics(
        s, b, risk_free_rate=risk_free_rate
    )

    for metric in METRICS:
        assert actual[metric][0] == pytest.approx(
            expected[metric], abs=1e-12
        )


def test_identical_series():
    s, _ = sample_returns()

    result = batch_statistics(s[None, :], s[None, :])

    for metric in METRICS:
        expected = 1.0 if metric == "beta" else 0.0

        assert result[metric][0] == pytest.approx(
            expected, abs=1e-12
        )


@pytest.mark.parametrize("method", ["moving", "stationary"])
def test_distribution_shape(method):
    s, b = sample_returns()

    result = bootstrap_distribution(
        s, b,
        method=method,
        block_size=21,
        replications=30,
        batch_size=8,
    )

    for metric in METRICS:
        assert result[metric].shape == (30,)
        assert np.isfinite(result[metric]).all()


@pytest.mark.parametrize("method", ["moving", "stationary"])
def test_batch_size_invariance(method):
    s, b = sample_returns()

    a = bootstrap_distribution(
        s, b,
        method=method,
        replications=30,
        batch_size=7,
        seed=42,
    )

    c = bootstrap_distribution(
        s, b,
        method=method,
        replications=30,
        batch_size=16,
        seed=42,
    )

    for metric in METRICS:
        np.testing.assert_allclose(
            a[metric], c[metric], atol=1e-12
        )


@pytest.mark.parametrize("method", ["moving", "stationary"])
def test_bootstrap_scalar_equivalence(method):
    s, b = sample_returns()

    actual = bootstrap_distribution(
        s, b,
        method=method,
        block_size=21,
        replications=12,
        batch_size=5,
        seed=42,
    )

    rng = np.random.default_rng(42)

    for i in range(12):
        idx = bootstrap_indices(
            len(s), 21, rng, method
        )

        expected = paired_statistics(s[idx], b[idx])

        for metric in METRICS:
            assert actual[metric][i] == pytest.approx(
                expected[metric], abs=1e-12
            )


def test_seed_changes_distribution():
    s, b = sample_returns()

    a = bootstrap_distribution(
        s, b, replications=20, seed=42
    )

    c = bootstrap_distribution(
        s, b, replications=20, seed=43
    )

    assert not np.array_equal(
        a["cagr_difference"],
        c["cagr_difference"],
    )


def test_constant_benchmark():
    s, _ = sample_returns()

    result = batch_statistics(
        s[None, :],
        np.zeros((1, len(s))),
    )

    assert np.isnan(result["beta"][0])
    assert np.isnan(result["alpha"][0])
    assert np.isnan(result["sharpe_difference"][0])


def test_invalid_replications_reported():
    result = summarize_distribution(
        [0.01, np.nan, 0.02], 0.01
    )

    assert result["valid_replications"] == 2
    assert result["invalid_replications"] == 1
    assert np.isnan(result["p_value"])
    assert np.isnan(result["ci_lower"])


def test_distribution_summary():
    samples = np.linspace(-1, 1, 1001)

    result = summarize_distribution(samples, 0.0)

    assert result["ci_lower"] == pytest.approx(-0.95)
    assert result["ci_upper"] == pytest.approx(0.95)
    assert result["p_value"] == 1.0


def test_descriptive_metric():
    result = summarize_distribution(
        [0.9, 1.0, 1.1],
        1.0,
        test=False,
    )

    assert np.isnan(result["p_value"])


def test_evaluate_pair():
    s, b = sample_returns()

    result = evaluate_pair(
        s, b,
        replications=30,
        batch_size=8,
    )

    assert len(result["summary"]) == 5
    assert result["elapsed_seconds"] >= 0

    for row in result["summary"]:
        assert row["valid_replications"] == 30


def test_mismatched_returns():
    with pytest.raises(ValueError):
        bootstrap_distribution(
            np.zeros(100),
            np.zeros(99),
            replications=10,
        )


@pytest.mark.parametrize("batch_size", [0, -1, 2.5])
def test_invalid_batch_size(batch_size):
    s, b = sample_returns()

    with pytest.raises(ValueError):
        bootstrap_distribution(
            s, b,
            replications=10,
            batch_size=batch_size,
        )


def test_invalid_replications():
    s, b = sample_returns()

    with pytest.raises(ValueError):
        bootstrap_distribution(
            s, b, replications=1
        )
