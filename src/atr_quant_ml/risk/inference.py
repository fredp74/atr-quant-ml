"""Statistical inference for quantitative strategies.

AlgoTradingResearch - ATR Quant ML
BUILD 010 - Statistical Robustness
"""

import numpy as np


def _validate_returns(returns):
    values = np.asarray(returns, dtype=float)

    if values.ndim != 1 or len(values) < 2:
        raise ValueError("Expected at least two returns")

    if not np.isfinite(values).all():
        raise ValueError("Returns must be finite")

    if np.any(values <= -1.0):
        raise ValueError("Returns must be greater than -1")

    return values


def _validate_periods(periods_per_year):
    if not np.isfinite(periods_per_year):
        raise ValueError("Invalid annualization factor")

    if periods_per_year <= 0:
        raise ValueError("Annualization factor must be positive")


def _daily_risk_free(risk_free_rate, periods_per_year):
    if not np.isfinite(risk_free_rate) or risk_free_rate <= -1:
        raise ValueError("Invalid risk-free rate")

    return np.expm1(
        np.log1p(risk_free_rate) / periods_per_year
    )


def annualized_cagr(
    returns,
    periods_per_year=252,
):
    """Geometric annualized return."""

    r = _validate_returns(returns)
    _validate_periods(periods_per_year)

    return float(
        np.expm1(
            np.log1p(r).mean() * periods_per_year
        )
    )


def annualized_sharpe(
    returns,
    periods_per_year=252,
    risk_free_rate=0.0,
):
    """Annualized arithmetic excess-return Sharpe."""

    r = _validate_returns(returns)
    _validate_periods(periods_per_year)

    rf = _daily_risk_free(
        risk_free_rate, periods_per_year
    )

    excess = r - rf
    volatility = excess.std(ddof=1)

    if volatility <= 1e-15:
        return float("nan")

    return float(
        excess.mean()
        / volatility
        * np.sqrt(periods_per_year)
    )


def annualized_alpha_beta(
    strategy,
    benchmark,
    periods_per_year=252,
    risk_free_rate=0.0,
):
    """OLS intercept and slope against a benchmark.

    Alpha is annualized arithmetically.
    """

    s = _validate_returns(strategy)
    b = _validate_returns(benchmark)

    _validate_periods(periods_per_year)

    if s.shape != b.shape:
        raise ValueError("Return series must be aligned")

    rf = _daily_risk_free(
        risk_free_rate, periods_per_year
    )

    x = b - rf
    y = s - rf

    xc = x - x.mean()
    yc = y - y.mean()

    denominator = np.dot(xc, xc)

    if denominator <= 1e-30:
        return float("nan"), float("nan")

    beta = np.dot(xc, yc) / denominator
    alpha = y.mean() - beta * x.mean()

    return (
        float(alpha * periods_per_year),
        float(beta),
    )


def paired_statistics(
    strategy,
    benchmark,
    periods_per_year=252,
    risk_free_rate=0.0,
):
    """Calculate paired strategy comparison statistics."""

    s = _validate_returns(strategy)
    b = _validate_returns(benchmark)

    if s.shape != b.shape:
        raise ValueError("Return series must be aligned")

    strategy_cagr = annualized_cagr(
        s, periods_per_year
    )

    benchmark_cagr = annualized_cagr(
        b, periods_per_year
    )

    strategy_sharpe = annualized_sharpe(
        s, periods_per_year, risk_free_rate
    )

    benchmark_sharpe = annualized_sharpe(
        b, periods_per_year, risk_free_rate
    )

    alpha, beta = annualized_alpha_beta(
        s, b, periods_per_year, risk_free_rate
    )

    return {
        "strategy_cagr": strategy_cagr,
        "benchmark_cagr": benchmark_cagr,
        "cagr_difference": strategy_cagr - benchmark_cagr,
        "strategy_sharpe": strategy_sharpe,
        "benchmark_sharpe": benchmark_sharpe,
        "sharpe_difference": (
            strategy_sharpe - benchmark_sharpe
        ),
        "annualized_mean_difference": float(
            (s - b).mean() * periods_per_year
        ),
        "alpha": alpha,
        "beta": beta,
    }


def _validate_distribution(samples):
    values = np.asarray(samples, dtype=float)

    if values.ndim != 1 or len(values) < 2:
        raise ValueError("Invalid bootstrap distribution")

    if not np.isfinite(values).all():
        raise ValueError("Bootstrap samples must be finite")

    return values


def confidence_interval(
    samples,
    confidence_level=0.95,
):
    """Percentile bootstrap confidence interval."""

    values = _validate_distribution(samples)

    if not 0 < confidence_level < 1:
        raise ValueError("Invalid confidence level")

    tail = (1.0 - confidence_level) / 2.0

    lower, upper = np.quantile(
        values,
        [tail, 1.0 - tail],
    )

    return float(lower), float(upper)


def bootstrap_win_probability(
    samples,
    null_value=0.0,
):
    """Fraction of bootstrap estimates above null_value.

    This is descriptive, not a posterior probability
    and not a statistical p-value.
    """

    values = _validate_distribution(samples)

    if not np.isfinite(null_value):
        raise ValueError("Invalid null value")

    return float(np.mean(values > null_value))


def bootstrap_pvalue(
    samples,
    observed,
    null_value=0.0,
    alternative="two-sided",
):
    """Approximate centered-bootstrap hypothesis test.

    The bootstrap estimation errors approximate the
    sampling distribution under the null hypothesis.
    """

    values = _validate_distribution(samples)

    if not np.isfinite(observed):
        raise ValueError("Invalid observed statistic")

    if not np.isfinite(null_value):
        raise ValueError("Invalid null value")

    errors = values - observed
    observed_error = observed - null_value

    if alternative == "two-sided":
        count = np.count_nonzero(
            np.abs(errors) >= abs(observed_error)
        )

    elif alternative == "greater":
        count = np.count_nonzero(
            errors >= observed_error
        )

    elif alternative == "less":
        count = np.count_nonzero(
            errors <= observed_error
        )

    else:
        raise ValueError("Unsupported alternative")

    return float(
        (count + 1) / (len(values) + 1)
    )


def holm_adjust(pvalues):
    """Holm-Bonferroni adjusted p-values."""

    p = np.asarray(pvalues, dtype=float)

    if p.ndim != 1:
        raise ValueError("Expected one-dimensional p-values")

    if not np.isfinite(p).all():
        raise ValueError("P-values must be finite")

    if np.any((p < 0) | (p > 1)):
        raise ValueError("P-values must be between 0 and 1")

    n = len(p)

    if n == 0:
        return p.copy()

    order = np.argsort(p, kind="stable")
    ranked = p[order]

    adjusted = np.maximum.accumulate(
        ranked * (n - np.arange(n))
    )

    adjusted = np.minimum(adjusted, 1.0)

    result = np.empty(n, dtype=float)
    result[order] = adjusted

    return result
