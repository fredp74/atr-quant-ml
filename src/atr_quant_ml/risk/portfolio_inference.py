"""Paired portfolio inference on frozen realized returns."""

import numpy as np


from .bootstrap import bootstrap_indices


METRICS = (
    "cagr_delta",
    "sharpe_delta",
    "mean_daily_log_return_delta",
)


def portfolio_statistics(returns, periods_per_year=252):
    """Return CAGR, Sharpe and mean log return by portfolio."""

    x = np.asarray(returns, dtype=float)

    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("Expected chronological return matrix")

    if not np.isfinite(x).all() or (x <= -1).any():
        raise ValueError("Invalid portfolio returns")

    mean_log = np.log1p(x).mean(axis=0)
    mean = x.mean(axis=0)
    volatility = x.std(axis=0, ddof=0)

    sharpe = np.divide(
        mean * np.sqrt(periods_per_year),
        volatility,
        out=np.full(mean.shape, np.nan),
        where=volatility > 1e-15,
    )

    cagr = np.expm1(
        periods_per_year * mean_log
    )

    return np.column_stack(
        [cagr, sharpe, mean_log]
    )


def paired_deltas(returns, periods_per_year=252):
    stats = portfolio_statistics(
        returns, periods_per_year
    )

    return stats[0] - stats[1:]


def bootstrap_portfolios(
    returns,
    method,
    block_size,
    replications,
    seed,
    periods_per_year=252,
):
    """Resample all portfolios using identical indices."""

    x = np.asarray(returns, dtype=float)

    observed = paired_deltas(
        x, periods_per_year
    )

    if x.shape[1] < 2 or replications < 1:
        raise ValueError("Invalid bootstrap dimensions")

    rng = np.random.default_rng(seed)

    distribution = np.empty(
        (replications, *observed.shape),
        dtype=float,
    )

    for i in range(replications):
        indices = bootstrap_indices(
            len(x),
            block_size,
            rng,
            method,
        )

        distribution[i] = paired_deltas(
            x[indices], periods_per_year
        )

    return observed, distribution


def holm_adjust(p_values):
    """Holm step-down family-wise error correction."""

    p = np.asarray(p_values, dtype=float)

    if (
        p.ndim != 1
        or p.size == 0
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("Invalid p-values")

    order = np.argsort(p, kind="stable")

    adjusted = np.maximum.accumulate(
        p[order] * np.arange(len(p), 0, -1)
    ).clip(0, 1)

    result = np.empty_like(p)
    result[order] = adjusted

    return result


def summarize_distribution(
    observed,
    distribution,
    confidence_level=0.95,
):
    """Marginal intervals and centered bootstrap tests."""

    samples = np.asarray(
        distribution, dtype=float
    )

    valid = np.isfinite(samples)
    n = len(samples)
    valid_count = int(valid.sum())

    testable = (
        np.isfinite(observed)
        and valid_count == n
        and n > 0
    )

    row = {
        "observed": float(observed),
        "replications": n,
        "valid_replications": valid_count,
        "invalid_replications": n - valid_count,
        "testable": bool(testable),
        "bootstrap_mean": np.nan,
        "bootstrap_std": np.nan,
        "ci_lower": np.nan,
        "ci_upper": np.nan,
        "positive_fraction": np.nan,
        "p_value": np.nan,
    }

    if not testable:
        return row

    alpha = 1 - confidence_level

    lower, upper = np.quantile(
        samples,
        [alpha / 2, 1 - alpha / 2],
    )

    extreme = np.count_nonzero(
        np.abs(samples - observed)
        >= abs(observed)
    )

    row.update({
        "bootstrap_mean": float(samples.mean()),
        "bootstrap_std": float(samples.std(ddof=0)),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "positive_fraction": float(
            (samples > 0).mean()
        ),
        "p_value": (extreme + 1) / (n + 1),
    })

    return row
