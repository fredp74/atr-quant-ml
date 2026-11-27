"""EXP004 economic benchmark comparison."""

import hashlib
import json
import shutil
import tempfile

from pathlib import Path

import numpy as np
import pandas as pd

from atr_quant_ml.backtesting.allocation import (
    dynamic_passive_allocation,
    walk_forward_allocations,
)

from atr_quant_ml.backtesting.comparison import (
    passive_allocation,
    volatility_matched_weight,
)


SOURCE = Path(
    "artifacts/signal_optimization/EXP004"
)

OUTPUT = Path(
    "artifacts/signal_benchmarks/EXP004"
)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def verify_source():

    manifest = SOURCE / "SHA256SUMS.txt"

    hashes = {}

    for line in manifest.read_text(
        encoding="utf-8"
    ).splitlines():

        digest, filename = line.split(maxsplit=1)
        filename = filename.strip()

        actual = sha256(SOURCE / filename)

        if actual != digest:
            raise ValueError(
                f"Integrity failure: {filename}"
            )

        hashes[filename] = digest

    return hashes


def load_daily(filename):

    return pd.read_csv(
        SOURCE / filename,
        parse_dates=["Date"],
    ).set_index("Date")


def main():

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    source_hashes = verify_source()

    optimized = load_daily("exp004_daily.csv")
    baseline = load_daily("exp003_baseline_daily.csv")

    selections = pd.read_csv(
        SOURCE / "selected_policies.csv"
    )

    summary = pd.read_csv(
        SOURCE / "performance_summary.csv"
    )

    assert len(optimized) == 6824
    assert optimized.index.equals(baseline.index)

    pd.testing.assert_series_equal(
        optimized["asset_return"],
        baseline["asset_return"],
    )

    asset = optimized["asset_return"]

    exposure = float(
        optimized["position"].mean()
    )

    volatility_weight = volatility_matched_weight(
        asset,
        optimized["net_return"],
    )

    for _, row in selections.iterrows():

        assert pd.Timestamp(
            row["calibration_end"]
        ) < pd.Timestamp(
            row["validation_start"]
        )

    allocations = walk_forward_allocations(
        optimized["fold"],
        selections,
    )

    frames = {
        "exp004": optimized,
        "exp003_baseline": baseline,
    }

    rows = summary.to_dict("records")

    benchmarks = [
        ("buy_and_hold", "Buy & Hold SPY", 1.0),
        ("passive_25", "Passive 25%", 0.25),
        ("passive_50", "Passive 50%", 0.50),
        ("passive_75", "Passive 75%", 0.75),
        (
            "exposure_matched",
            "Exposure Matched Ex Post",
            exposure,
        ),
        (
            "volatility_matched",
            "Volatility Matched Ex Post",
            volatility_weight,
        ),
    ]

    for identifier, name, weight in benchmarks:

        frame, metrics = passive_allocation(
            asset,
            weight,
        )

        frames[identifier] = frame

        rows.append({
            "strategy": name,
            **metrics,
        })

    dynamic, metrics = dynamic_passive_allocation(
        asset,
        allocations,
    )

    frames["walk_forward_ex_ante"] = dynamic

    rows.append({
        "strategy": "Walk-Forward Exposure Ex Ante",
        **metrics,
    })

    result = pd.DataFrame(rows)

    assert len(frames) == 9
    assert len(result) == 9

    for name, frame in frames.items():

        assert frame.index.equals(optimized.index), name

        pd.testing.assert_series_equal(
            frame["asset_return"],
            asset,
        )

        assert np.isfinite(frame["net_return"]).all()
        assert (frame["net_return"] > -1).all()
        assert np.isfinite(frame["equity"]).all()

    reference = result.loc[
        result["strategy"] == "EXP004 Optimized"
    ].iloc[0]

    deltas = []

    for _, row in result.iterrows():

        if row["strategy"] == "EXP004 Optimized":
            continue

        deltas.append({
            "benchmark": row["strategy"],
            "cagr_difference": (
                reference["cagr"] - row["cagr"]
            ),
            "sharpe_difference": (
                reference["sharpe"] - row["sharpe"]
            ),
            "drawdown_difference": (
                reference["max_drawdown"]
                - row["max_drawdown"]
            ),
            "equity_difference": (
                reference["final_equity"]
                - row["final_equity"]
            ),
        })

    differences = pd.DataFrame(deltas)

    daily_returns = pd.DataFrame({
        name: frame["net_return"]
        for name, frame in frames.items()
    })

    metadata = {
        "experiment": "EXP004",
        "build": "011",
        "observations": len(asset),
        "start": str(asset.index[0]),
        "end": str(asset.index[-1]),
        "initial_capital": 100000,
        "commission_bps": 5,
        "slippage_bps": 2,
        "cash_yield": 0,
        "periods_per_year": 252,
        "strategies": len(frames),
        "ex_post_exposure": exposure,
        "ex_post_volatility_weight": volatility_weight,
        "ex_ante_mean_allocation": float(
            allocations.mean()
        ),
        "ex_ante_fold_allocations": {
            str(fold): float(group.iloc[0])
            for fold, group in allocations.groupby(
                optimized["fold"]
            )
        },
        "source_sha256": source_hashes,
        "model_retraining": False,
        "final_holdout_used": False,
        "inference_scope": "exploratory",
    }

    assert verify_source() == source_hashes

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    staging = Path(tempfile.mkdtemp(
        prefix=".exp004-benchmarks-",
        dir=OUTPUT.parent,
    ))

    try:

        for name, frame in frames.items():

            frame.to_csv(
                staging / f"{name}_daily.csv",
                index_label="Date",
            )

        result.to_csv(
            staging / "performance_summary.csv",
            index=False,
        )

        differences.to_csv(
            staging / "benchmark_deltas.csv",
            index=False,
        )

        daily_returns.to_csv(
            staging / "paired_daily_returns.csv",
            index_label="Date",
        )

        allocations.to_csv(
            staging / "ex_ante_allocations.csv",
            index_label="Date",
        )

        (staging / "research_metadata.json").write_text(
            json.dumps(
                metadata,
                indent=2,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )

        manifest = "\n".join(
            f"{sha256(path)}  {path.name}"
            for path in sorted(staging.iterdir())
            if path.is_file()
        ) + "\n"

        (staging / "SHA256SUMS.txt").write_bytes(
            manifest.encode("utf-8")
        )

        assert verify_source() == source_hashes

        if OUTPUT.exists():
            raise FileExistsError(OUTPUT)

        staging.rename(OUTPUT)

    finally:

        if staging.exists():
            shutil.rmtree(staging)

    columns = [
        "strategy",
        "final_equity",
        "cagr",
        "annual_volatility",
        "max_drawdown",
        "sharpe",
        "turnover",
        "market_exposure",
    ]

    print("===== EXP004 ECONOMIC COMPARISON =====")
    print(result[columns].to_string(index=False))

    print("\n===== BENCHMARK DELTAS =====")
    print(differences.to_string(index=False))

    print("\n===== RESEARCH INTEGRITY =====")
    print("Strategies:", len(frames))
    print("Paired observations:", len(daily_returns))
    print("Source integrity: PASS")
    print("Output:", OUTPUT)

    print(
        "\nSTATUS: EXP004 ECONOMIC ARCHIVE CREATED"
    )


if __name__ == "__main__":
    main()
