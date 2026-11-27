"""Vectorized statistical robustness engine.

AlgoTradingResearch - ATR Quant ML
BUILD 010
"""

from numbers import Integral
from time import perf_counter

import numpy as np

from atr_quant_ml.risk.bootstrap import bootstrap_indices
from atr_quant_ml.risk.inference import (
    paired_statistics,
    confidence_interval,
    bootstrap_pvalue,
    bootstrap_win_probability,
)


METRICS = (
    "cagr_difference",
    "sharpe_difference",
    "annualized_mean_difference",
    "alpha",
    "beta",
)

TESTED_METRICS = (
    "cagr_difference",
    "sharpe_difference",
    "alpha",
)


def _validate_pair(strategy, benchmark):
    s = np.asarray(strategy, dtype=np.float64)
    b = np.asarray(benchmark, dtype=np.float64)

    if s.ndim != 1 or b.ndim != 1:
        raise ValueError("Expected one-dimensional returns")

    if s.shape != b.shape or len(s) < 2:
        raise ValueError("Returns must be aligned")

    if not np.isfinite(s).all() or not np.isfinite(b).all():
        raise ValueError("Returns must be finite")

    if np.any(s <= -1) or np.any(b <= -1):
        raise ValueError("Returns must be greater than -1")

    return s, b


def _positive_integer(value, name, minimum=1):
    if not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"Invalid {name}: {value}")


def batch_statistics(
    strategy,
    benchmark,
    periods_per_year=252,
    risk_free_rate=0.0,
):
    """Calculate statistics across rows of return matrices."""

    s = np.asarray(strategy, dtype=np.float64)
    b = np.asarray(benchmark, dtype=np.float64)

    if s.ndim != 2 or b.ndim != 2:
        raise ValueError("Expected two-dimensional matrices")

    if s.shape != b.shape or s.shape[1] < 2:
        raise ValueError("Matrices must have equal shape")

    if not np.isfinite(s).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite returns")

    if np.any(s <= -1) or np.any(b <= -1):
        raise ValueError("Invalid financial returns")

    if not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("Invalid annualization factor")

    if not np.isfinite(risk_free_rate) or risk_free_rate <= -1:
        raise ValueError("Invalid risk-free rate")

    periods = float(periods_per_year)

    rf = np.expm1(
        np.log1p(risk_free_rate) / periods
    )

    s_mean = s.mean(axis=1)
    b_mean = b.mean(axis=1)

    s_cagr = np.expm1(
        np.log1p(s).mean(axis=1) * periods
    )

    b_cagr = np.expm1(
        np.log1p(b).mean(axis=1) * periods
    )

    s_std = s.std(axis=1, ddof=1)
    b_std = b.std(axis=1, ddof=1)

    s_sharpe = np.full(len(s), np.nan)
    b_sharpe = np.full(len(b), np.nan)

    np.divide(
        (s_mean - rf) * np.sqrt(periods),
        s_std,
        out=s_sharpe,
        where=s_std > 1e-15,
    )

    np.divide(
        (b_mean - rf) * np.sqrt(periods),
        b_std,
        out=b_sharpe,
        where=b_std > 1e-15,
    )

    sc = s - s_mean[:, None]
    bc = b - b_mean[:, None]

    covariance = np.einsum("ij,ij->i", sc, bc)
    variance = np.einsum("ij,ij->i", bc, bc)

    beta = np.full(len(s), np.nan)

    np.divide(
        covariance,
        variance,
        out=beta,
        where=variance > 1e-30,
    )

    alpha = (
        (s_mean - rf)
        - beta * (b_mean - rf)
    ) * periods

    return {
        "cagr_difference": s_cagr - b_cagr,
        "sharpe_difference": s_sharpe - b_sharpe,
        "annualized_mean_difference": (
            s_mean - b_mean
        ) * periods,
        "alpha": alpha,
        "beta": beta,
    }


def bootstrap_distribution(
    strategy,
    benchmark,
    method="moving",
    block_size=63,
    replications=10000,
    batch_size=128,
    seed=42,
    periods_per_year=252,
    risk_free_rate=0.0,
):
    """Generate paired bootstrap statistic distributions."""

    s, b = _validate_pair(strategy, benchmark)

    _positive_integer(replications, "replications", 2)
    _positive_integer(batch_size, "batch_size")

    rng = np.random.default_rng(seed)

    result = {
        metric: np.empty(replications, dtype=np.float64)
        for metric in METRICS
    }

    n = len(s)

    for start in range(0, replications, batch_size):

        stop = min(start + batch_size, replications)
        size = stop - start

        indices = np.empty((size, n), dtype=np.int64)

        for row in range(size):
            indices[row] = bootstrap_indices(
                n,
                block_size,
                rng,
                method,
            )

        statistics = batch_statistics(
            s[indices],
            b[indices],
            periods_per_year,
            risk_free_rate,
        )

        for metric in METRICS:
            result[metric][start:stop] = statistics[metric]

    return result


def summarize_distribution(
    samples,
    observed,
    confidence_level=0.95,
    test=True,
):
    """Summarize one bootstrap statistic.

    Undefined replicates are reported explicitly.
    No inference is produced if any replicate is invalid.
    """

    samples = np.asarray(samples, dtype=np.float64)

    if samples.ndim != 1 or len(samples) < 2:
        raise ValueError("Invalid bootstrap distribution")

    if not 0 < confidence_level < 1:
        raise ValueError("Invalid confidence level")

    valid = np.isfinite(samples)
    count = int(valid.sum())

    result = {
        "observed": float(observed),
        "replications": len(samples),
        "valid_replications": count,
        "invalid_replications": len(samples) - count,
        "bootstrap_mean": np.nan,
        "bootstrap_std": np.nan,
        "bootstrap_bias": np.nan,
        "ci_lower": np.nan,
        "ci_upper": np.nan,
        "positive_fraction": np.nan,
        "p_value": np.nan,
    }

    if count != len(samples) or not np.isfinite(observed):
        return result

    lower, upper = confidence_interval(
        samples, confidence_level
    )

    result.update({
        "bootstrap_mean": float(samples.mean()),
        "bootstrap_std": float(samples.std(ddof=1)),
        "bootstrap_bias": float(samples.mean() - observed),
        "ci_lower": lower,
        "ci_upper": upper,
        "positive_fraction": bootstrap_win_probability(samples),
    })

    if test:
        result["p_value"] = bootstrap_pvalue(
            samples,
            observed,
            alternative="two-sided",
        )

    return result


def evaluate_pair(
    strategy,
    benchmark,
    method="moving",
    block_size=63,
    replications=10000,
    batch_size=128,
    seed=42,
    periods_per_year=252,
    risk_free_rate=0.0,
    confidence_level=0.95,
):
    """Evaluate one strategy/benchmark configuration."""

    started = perf_counter()

    observed = paired_statistics(
        strategy,
        benchmark,
        periods_per_year,
        risk_free_rate,
    )

    distributions = bootstrap_distribution(
        strategy,
        benchmark,
        method=method,
        block_size=block_size,
        replications=replications,
        batch_size=batch_size,
        seed=seed,
        periods_per_year=periods_per_year,
        risk_free_rate=risk_free_rate,
    )

    summary = []

    for metric in METRICS:
        row = summarize_distribution(
            distributions[metric],
            observed[metric],
            confidence_level,
            test=metric in TESTED_METRICS,
        )

        row["metric"] = metric
        summary.append(row)

    return {
        "observed": observed,
        "summary": summary,
        "elapsed_seconds": perf_counter() - started,
    }
