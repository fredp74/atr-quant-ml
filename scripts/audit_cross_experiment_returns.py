"""Cross-experiment market data integrity audit.

AlgoTradingResearch - ATR Quant ML
BUILD 010
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd


ROOT = Path("artifacts/benchmark_comparison")

EXPERIMENTS = [
    "EXP001",
    "EXP002",
    "EXP003",
]

FILES = [
    "atr_lstm_daily.csv",
    "buy_and_hold_daily.csv",
    "exposure_matched_daily.csv",
    "volatility_matched_daily.csv",
]

TOLERANCE = 1e-12

data = {}
results = []

print("=" * 76)
print("ATR QUANT ML - CROSS-EXPERIMENT DATA INTEGRITY AUDIT")
print("=" * 76)

for experiment in EXPERIMENTS:

    data[experiment] = {}

    for filename in FILES:

        path = ROOT / experiment / filename

        df = pd.read_csv(
            path,
            parse_dates=["Date"],
        ).set_index("Date")

        assert len(df) == 7332, path
        assert df.index.is_unique, path
        assert df.index.is_monotonic_increasing, path
        assert not df.index.hasnans, path

        for column in ["asset_return", "net_return"]:
            assert np.isfinite(df[column]).all(), path

        assert (df["asset_return"] > -1).all(), path
        assert (df["net_return"] > -1).all(), path

        data[experiment][filename] = df

        print(
            f"{experiment} | {filename:30s} | "
            f"{len(df)} rows"
        )


print("\n===== WITHIN-EXPERIMENT CONSISTENCY =====")

for experiment in EXPERIMENTS:

    reference = data[experiment][FILES[0]]

    for filename in FILES[1:]:

        candidate = data[experiment][filename]

        assert reference.index.equals(candidate.index)

        delta = (
            candidate["asset_return"]
            - reference["asset_return"]
        )

        maximum = float(delta.abs().max())

        print(
            f"{experiment} | {filename:30s} | "
            f"Max difference: {maximum:.12e}"
        )


print("\n===== CROSS-EXPERIMENT CONSISTENCY =====")

for exp_a, exp_b in combinations(EXPERIMENTS, 2):

    a = data[exp_a]["atr_lstm_daily.csv"]
    b = data[exp_b]["atr_lstm_daily.csv"]

    assert a.index.equals(b.index), (
        f"Date mismatch: {exp_a} vs {exp_b}"
    )

    x = a["asset_return"]
    y = b["asset_return"]

    delta = y - x
    absolute = delta.abs()

    mismatch = absolute > TOLERANCE

    correlation = x.corr(y)

    cagr_a = np.expm1(
        np.log1p(x).mean() * 252
    )

    cagr_b = np.expm1(
        np.log1p(y).mean() * 252
    )

    cumulative_a = np.exp(np.log1p(x).sum())
    cumulative_b = np.exp(np.log1p(y).sum())

    print("\n" + "-" * 76)
    print(f"{exp_a} vs {exp_b}")
    print("-" * 76)

    print("Observations:", len(delta))
    print("Exact differences:", int((delta != 0).sum()))
    print("Differences > 1e-12:", int(mismatch.sum()))
    print("Differences > 1e-8:", int((absolute > 1e-8).sum()))
    print("Differences > 1e-6:", int((absolute > 1e-6).sum()))
    print("Differences > 1e-4:", int((absolute > 1e-4).sum()))

    print("Mean difference:", f"{delta.mean():.12e}")
    print("Mean absolute difference:", f"{absolute.mean():.12e}")
    print("Median absolute difference:", f"{absolute.median():.12e}")
    print("Maximum absolute difference:", f"{absolute.max():.12e}")
    print("RMSE:", f"{np.sqrt(np.mean(delta**2)):.12e}")
    print("Correlation:", f"{correlation:.12f}")

    print(f"{exp_a} asset CAGR: {cagr_a:.10%}")
    print(f"{exp_b} asset CAGR: {cagr_b:.10%}")

    print(
        "CAGR difference (bps):",
        f"{(cagr_b - cagr_a) * 10000:.8f}",
    )

    print(f"{exp_a} cumulative factor: {cumulative_a:.10f}")
    print(f"{exp_b} cumulative factor: {cumulative_b:.10f}")

    if mismatch.any():

        print(
            "First mismatch:",
            delta.index[mismatch][0].date(),
        )

        print(
            "Last mismatch:",
            delta.index[mismatch][-1].date(),
        )

    comparison = pd.DataFrame({
        exp_a: x,
        exp_b: y,
        "difference": delta,
        "absolute_difference": absolute,
        "difference_bps": delta * 10000,
    })

    print("\nTOP 10 ABSOLUTE DIFFERENCES")

    print(
        comparison.sort_values(
            "absolute_difference",
            ascending=False,
        ).head(10).to_string(
            float_format=lambda v: f"{v:.12f}"
        )
    )

    results.append({
        "experiment_a": exp_a,
        "experiment_b": exp_b,
        "observations": len(delta),
        "mismatches": int(mismatch.sum()),
        "mean_absolute_difference": float(absolute.mean()),
        "max_absolute_difference": float(absolute.max()),
        "correlation": float(correlation),
        "cagr_a": float(cagr_a),
        "cagr_b": float(cagr_b),
        "cagr_difference_bps": float(
            (cagr_b - cagr_a) * 10000
        ),
    })


print("\n===== BUY AND HOLD CONSISTENCY =====")

for exp_a, exp_b in combinations(EXPERIMENTS, 2):

    a = data[exp_a]["buy_and_hold_daily.csv"]
    b = data[exp_b]["buy_and_hold_daily.csv"]

    assert a.index.equals(b.index)

    delta = b["net_return"] - a["net_return"]

    print(
        f"{exp_a} vs {exp_b} | "
        f"Max net return difference: "
        f"{delta.abs().max():.12e} | "
        f"Mismatches: "
        f"{int((delta.abs() > TOLERANCE).sum())}"
    )


output = Path("artifacts/data_integrity")
output.mkdir(parents=True, exist_ok=True)

summary = pd.DataFrame(results)

summary.to_csv(
    output / "cross_experiment_returns.csv",
    index=False,
)

print("\n===== FINAL AUDIT SUMMARY =====")

print(summary.to_string(index=False))

print("\nArtifact:", output / "cross_experiment_returns.csv")

print("\n" + "=" * 76)

if summary["mismatches"].sum() == 0:
    print("STATUS: CROSS-EXPERIMENT INTEGRITY PASSED")
else:
    print("STATUS: CROSS-EXPERIMENT MISMATCH CONFIRMED")

print("=" * 76)
