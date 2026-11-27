import numpy as np
import pytest

from atr_quant_ml.risk.inference import (
    annualized_cagr,
    annualized_sharpe,
    annualized_alpha_beta,
    paired_statistics,
    confidence_interval,
    bootstrap_win_probability,
    bootstrap_pvalue,
    holm_adjust,
)


def test_cagr_constant_returns():
    r = np.full(252, 0.001)

    expected = 1.001 ** 252 - 1

    assert annualized_cagr(r) == pytest.approx(expected)


def test_cagr_zero_returns():
    assert annualized_cagr(np.zeros(252)) == 0.0


def test_cagr_negative_returns():
    assert annualized_cagr(
        np.full(252, -0.001)
    ) < 0


def test_sharpe_formula():
    r = np.array([0.01, -0.005, 0.02, -0.01])

    expected = (
        r.mean() / r.std(ddof=1) * np.sqrt(252)
    )

    assert annualized_sharpe(r) == pytest.approx(expected)


def test_sharpe_zero_volatility():
    assert np.isnan(
        annualized_sharpe(np.zeros(252))
    )


def test_sharpe_risk_free_rate():
    r = np.array([0.01, -0.005, 0.02, -0.01])

    assert annualized_sharpe(
        r, risk_free_rate=0.04
    ) < annualized_sharpe(r)


def test_alpha_beta_known_relationship():
    rng = np.random.default_rng(42)

    benchmark = rng.normal(0.0003, 0.01, 1000)
    strategy = 0.0002 + 0.5 * benchmark

    alpha, beta = annualized_alpha_beta(
        strategy, benchmark
    )

    assert alpha == pytest.approx(0.0002 * 252)
    assert beta == pytest.approx(0.5)


def test_alpha_beta_identical_returns():
    r = np.array([0.01, -0.01, 0.02, 0.005])

    alpha, beta = annualized_alpha_beta(r, r)

    assert alpha == pytest.approx(0.0)
    assert beta == pytest.approx(1.0)


def test_alpha_beta_constant_benchmark():
    alpha, beta = annualized_alpha_beta(
        np.array([0.01, -0.01, 0.02]),
        np.zeros(3),
    )

    assert np.isnan(alpha)
    assert np.isnan(beta)


def test_paired_statistics_identical():
    r = np.array([0.01, -0.01, 0.02, 0.005])

    result = paired_statistics(r, r)

    assert result["cagr_difference"] == pytest.approx(0)
    assert result["sharpe_difference"] == pytest.approx(0)
    assert result["alpha"] == pytest.approx(0)
    assert result["beta"] == pytest.approx(1)


def test_paired_statistics_outperformance():
    benchmark = np.array([0.01, -0.01, 0.02, 0.005])
    strategy = benchmark + 0.001

    result = paired_statistics(strategy, benchmark)

    assert result["cagr_difference"] > 0
    assert result["sharpe_difference"] > 0
    assert result["alpha"] > 0


def test_confidence_interval():
    samples = np.linspace(-1, 1, 10001)

    lower, upper = confidence_interval(samples)

    assert lower == pytest.approx(-0.95)
    assert upper == pytest.approx(0.95)


def test_win_probability():
    samples = np.array([-2, -1, 0, 1, 2])

    assert bootstrap_win_probability(samples) == 0.4


def test_pvalue_under_null():
    rng = np.random.default_rng(42)
    samples = rng.normal(0, 1, 10000)

    assert bootstrap_pvalue(samples, 0.0) == 1.0


def test_pvalue_strong_positive_effect():
    rng = np.random.default_rng(42)
    samples = rng.normal(5, 1, 10000)

    p = bootstrap_pvalue(
        samples, 5.0, alternative="greater"
    )

    assert p < 0.001
    assert p > 0


def test_pvalue_strong_negative_effect():
    rng = np.random.default_rng(42)
    samples = rng.normal(-5, 1, 10000)

    p = bootstrap_pvalue(
        samples, -5.0, alternative="less"
    )

    assert p < 0.001


def test_holm_known_values():
    result = holm_adjust([0.01, 0.04, 0.03])

    np.testing.assert_allclose(
        result, [0.03, 0.06, 0.06]
    )


def test_holm_preserves_order():
    p = np.array([0.04, 0.01, 0.03])
    adjusted = holm_adjust(p)

    np.testing.assert_allclose(
        adjusted, [0.06, 0.03, 0.06]
    )


def test_holm_bounds():
    p = np.array([0.5, 0.7, 0.9])

    adjusted = holm_adjust(p)

    assert np.all(adjusted >= p)
    assert np.all(adjusted <= 1)


def test_holm_empty():
    assert len(holm_adjust([])) == 0


@pytest.mark.parametrize(
    "returns",
    [
        [0.01],
        [0.01, np.nan],
        [0.01, np.inf],
        [0.01, -1.0],
    ],
)
def test_invalid_returns(returns):
    with pytest.raises(ValueError):
        annualized_cagr(returns)


def test_mismatched_returns():
    with pytest.raises(ValueError):
        paired_statistics(
            [0.01, 0.02],
            [0.01, 0.02, 0.03],
        )


@pytest.mark.parametrize("level", [0, 1, -0.5])
def test_invalid_confidence_level(level):
    with pytest.raises(ValueError):
        confidence_interval([0.1, 0.2], level)


@pytest.mark.parametrize(
    "pvalues",
    [[-0.1], [1.1], [np.nan]],
)
def test_invalid_pvalues(pvalues):
    with pytest.raises(ValueError):
        holm_adjust(pvalues)


def test_invalid_alternative():
    with pytest.raises(ValueError):
        bootstrap_pvalue(
            [0.1, 0.2],
            0.1,
            alternative="unknown",
        )
