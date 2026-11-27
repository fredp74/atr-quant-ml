"""Financial return series integrity controls.

AlgoTradingResearch - ATR Quant ML
BUILD 010
"""

import numpy as np


def compare_asset_returns(
    reference,
    candidate,
    periods_per_year=252,
):
    """Measure differences between aligned market returns."""

    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(candidate, dtype=np.float64)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Expected one-dimensional returns")

    if a.shape != b.shape or len(a) < 2:
        raise ValueError("Return series must be aligned")

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite asset returns")

    if np.any(a <= -1) or np.any(b <= -1):
        raise ValueError("Invalid asset returns")

    if (
        not np.isfinite(periods_per_year)
        or periods_per_year <= 0
    ):
        raise ValueError("Invalid annualization factor")

    delta = b - a
    absolute = np.abs(delta)

    cagr_a = np.expm1(
        np.log1p(a).mean() * periods_per_year
    )

    cagr_b = np.expm1(
        np.log1p(b).mean() * periods_per_year
    )

    if np.array_equal(a, b):
        correlation = 1.0

    elif a.std() == 0 or b.std() == 0:
        correlation = np.nan

    else:
        correlation = float(np.corrcoef(a, b)[0, 1])

    return {
        "observations": len(a),
        "exact_differences": int(np.count_nonzero(delta)),
        "mean_absolute_difference": float(absolute.mean()),
        "max_absolute_difference": float(absolute.max()),
        "rmse": float(np.sqrt(np.mean(delta**2))),
        "correlation": correlation,
        "reference_cagr": float(cagr_a),
        "candidate_cagr": float(cagr_b),
        "cagr_difference_bps": float(
            (cagr_b - cagr_a) * 10000
        ),
    }


def validate_asset_consistency(
    reference,
    candidate,
    atol,
    max_cagr_difference_bps,
    min_correlation,
    periods_per_year=252,
):
    """Validate economic and numerical consistency."""

    if not np.isfinite(atol) or atol < 0:
        raise ValueError("Invalid absolute tolerance")

    if (
        not np.isfinite(max_cagr_difference_bps)
        or max_cagr_difference_bps < 0
    ):
        raise ValueError("Invalid CAGR tolerance")

    if (
        not np.isfinite(min_correlation)
        or not -1 <= min_correlation <= 1
    ):
        raise ValueError("Invalid correlation threshold")

    result = compare_asset_returns(
        reference,
        candidate,
        periods_per_year,
    )

    failures = []

    if result["max_absolute_difference"] > atol:
        failures.append("daily_return_tolerance")

    if (
        abs(result["cagr_difference_bps"])
        > max_cagr_difference_bps
    ):
        failures.append("cagr_tolerance")

    if (
        not np.isfinite(result["correlation"])
        or result["correlation"] < min_correlation
    ):
        failures.append("correlation_threshold")

    result["passed"] = not failures
    result["failures"] = failures

    return result
