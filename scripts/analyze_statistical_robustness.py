"""Parallel statistical research orchestrator.

AlgoTradingResearch - ATR Quant ML
BUILD 010
"""

import os

# Avoid nested numerical-library thread pools.
# Must be set before importing NumPy.
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import argparse
import hashlib
import json
import multiprocessing
import platform
import subprocess

from concurrent.futures import (
    ProcessPoolExecutor,
    as_completed,
)
from pathlib import Path
from time import perf_counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml

from atr_quant_ml.risk.robustness import (
    evaluate_pair,
    TESTED_METRICS,
)
from atr_quant_ml.risk.inference import holm_adjust
from atr_quant_ml.risk.data_integrity import validate_asset_consistency



PROFILES = {
    "smoke": {
        "replications": 100,
        "batch_size": 64,
        "workers": 1,
    },
    "research": {
        "replications": 1000,
        "batch_size": 128,
        "workers": 4,
    },
    "full": {
        "replications": None,
        "batch_size": 256,
        "workers": 8,
    },
}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_returns(config):
    root = Path(config["data"]["directory"])
    expected = config["data"]["expected_observations"]
    periods = config["data"]["periods_per_year"]

    policy = config["data_integrity"]

    files = {
        config["strategy"]["name"]:
            config["strategy"]["filename"],
        **config["benchmarks"],
    }

    data = {}
    manifest = []
    integrity = []

    common_dates = None
    experiment_assets = {}

    for experiment in config["experiments"]:

        data[experiment] = {}
        local_asset = None

        for name, filename in files.items():

            path = root / experiment / filename
            df = pd.read_csv(path)

            dates = pd.DatetimeIndex(
                pd.to_datetime(df["Date"], errors="raise")
            )

            returns = df["net_return"].to_numpy(dtype=float)
            asset = df["asset_return"].to_numpy(dtype=float)

            if len(returns) != expected:
                raise ValueError(f"Unexpected row count: {path}")

            if (
                dates.hasnans
                or not dates.is_unique
                or not dates.is_monotonic_increasing
            ):
                raise ValueError(f"Invalid dates: {path}")

            if (
                not np.isfinite(returns).all()
                or not np.isfinite(asset).all()
                or np.any(returns <= -1)
                or np.any(asset <= -1)
            ):
                raise ValueError(f"Invalid returns: {path}")

            if common_dates is None:
                common_dates = dates

            elif not dates.equals(common_dates):
                raise ValueError(f"Date mismatch: {path}")

            if local_asset is None:
                local_asset = asset
                experiment_assets[experiment] = asset

            elif not np.allclose(
                asset,
                local_asset,
                rtol=0,
                atol=policy["within_experiment_atol"],
            ):
                raise ValueError(
                    f"Within-experiment asset mismatch: {path}"
                )

            data[experiment][name] = returns

            manifest.append({
                "experiment": experiment,
                "strategy": name,
                "path": str(path),
                "sha256": file_hash(path),
                "observations": len(returns),
                "start_date": str(dates.min().date()),
                "end_date": str(dates.max().date()),
            })

    from itertools import combinations

    for exp_a, exp_b in combinations(
        config["experiments"], 2
    ):
        result = validate_asset_consistency(
            experiment_assets[exp_a],
            experiment_assets[exp_b],
            atol=policy["cross_experiment_atol"],
            max_cagr_difference_bps=(
                policy["cross_experiment_max_cagr_difference_bps"]
            ),
            min_correlation=(
                policy["cross_experiment_min_correlation"]
            ),
            periods_per_year=periods,
        )

        record = {
            "experiment_a": exp_a,
            "experiment_b": exp_b,
            **result,
        }

        integrity.append(record)

        print(
            f"Integrity {exp_a}/{exp_b} | "
            f"max={result['max_absolute_difference']:.9e} | "
            f"CAGR delta={result['cagr_difference_bps']:.9f} bps | "
            f"passed={result['passed']}"
        )

        if not result["passed"]:
            raise ValueError(
                f"Cross-experiment mismatch: {exp_a}/{exp_b}: "
                f"{result['failures']}"
            )

    return data, manifest, integrity


def build_jobs(config, data, settings):
    jobs = []

    strategy_name = config["strategy"]["name"]
    base_seed = config["project"]["seed"]

    methods = config["bootstrap"]["methods"]
    blocks = config["bootstrap"]["block_sizes"]

    for experiment in config["experiments"]:

        strategy = data[experiment][strategy_name]

        for benchmark in config["benchmarks"]:

            benchmark_returns = data[experiment][benchmark]

            for method_id, method in enumerate(methods):

                for block_size in blocks:

                    # Shared draws across comparisons with
                    # the same method and block size.
                    seed = int(
                        np.random.SeedSequence([
                            base_seed,
                            method_id,
                            block_size,
                        ]).generate_state(1)[0]
                    )

                    jobs.append({
                        "job_id": len(jobs) + 1,
                        "experiment": experiment,
                        "benchmark": benchmark,
                        "strategy_returns": strategy,
                        "benchmark_returns": benchmark_returns,
                        "method": method,
                        "block_size": block_size,
                        "seed": seed,
                        "replications": settings["replications"],
                        "batch_size": settings["batch_size"],
                        "periods_per_year":
                            config["data"]["periods_per_year"],
                        "risk_free_rate":
                            config["inference"]["risk_free_rate"],
                        "confidence_level":
                            config["bootstrap"]["confidence_level"],
                    })

    return jobs


def run_job(job):
    result = evaluate_pair(
        job["strategy_returns"],
        job["benchmark_returns"],
        method=job["method"],
        block_size=job["block_size"],
        replications=job["replications"],
        batch_size=job["batch_size"],
        seed=job["seed"],
        periods_per_year=job["periods_per_year"],
        risk_free_rate=job["risk_free_rate"],
        confidence_level=job["confidence_level"],
    )

    identity = {
        key: job[key]
        for key in (
            "job_id",
            "experiment",
            "benchmark",
            "method",
            "block_size",
            "seed",
        )
    }

    summary = [
        {**identity, **row}
        for row in result["summary"]
    ]

    diagnostic = {
        **identity,
        "replications": job["replications"],
        "batch_size": job["batch_size"],
        "elapsed_seconds": result["elapsed_seconds"],
        "replications_per_second": (
            job["replications"]
            / max(result["elapsed_seconds"], 1e-12)
        ),
    }

    return summary, diagnostic


def apply_multiple_testing(summary, significance_level):
    tests = summary[
        summary["metric"].isin(TESTED_METRICS)
    ].copy()

    tests["p_adjusted"] = np.nan

    for metric in TESTED_METRICS:

        mask = tests["metric"].eq(metric)
        pvalues = tests.loc[mask, "p_value"].to_numpy()

        valid = np.isfinite(pvalues)

        # Undefined tests remain in the family with a
        # conservative placeholder of 1 for adjustment.
        adjusted = holm_adjust(
            np.where(valid, pvalues, 1.0)
        )

        adjusted[~valid] = np.nan

        tests.loc[mask, "p_adjusted"] = adjusted

    tests["significant"] = (
        tests["p_adjusted"] < significance_level
    )

    tests["conclusion"] = "inconclusive"

    tests.loc[
        tests["p_adjusted"].isna(),
        "conclusion",
    ] = "undefined"

    tests.loc[
        tests["significant"] & (tests["observed"] > 0),
        "conclusion",
    ] = "positive"

    tests.loc[
        tests["significant"] & (tests["observed"] < 0),
        "conclusion",
    ] = "negative"

    return tests


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/statistical_robustness.yaml",
    )

    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default="smoke",
    )

    parser.add_argument("--workers", type=int)
    parser.add_argument("--batch-size", type=int)

    args = parser.parse_args()

    config_path = Path(args.config)

    config = yaml.safe_load(
        config_path.read_text(encoding="utf-8")
    )

    if config["research"]["final_holdout_used"]:
        raise ValueError("Final holdout must remain reserved")

    if config["inference"]["multiple_testing"] != "holm":
        raise ValueError("Unsupported multiple testing method")

    settings = PROFILES[args.profile].copy()

    if settings["replications"] is None:
        settings["replications"] = (
            config["bootstrap"]["replications"]
        )

    if args.workers is not None:
        settings["workers"] = args.workers

    if args.batch_size is not None:
        settings["batch_size"] = args.batch_size

    if settings["workers"] < 1 or settings["batch_size"] < 1:
        raise ValueError("Invalid execution settings")

    significance = config["inference"]["significance_level"]

    if not 0 < significance < 1:
        raise ValueError("Invalid significance level")

    started = perf_counter()

    print("=" * 76)
    print("ATR QUANT ML - BUILD 010")
    print("PARALLEL STATISTICAL ROBUSTNESS RESEARCH")
    print("=" * 76)
    print("Profile:", args.profile)
    print("Settings:", settings)

    data, manifest, integrity = load_returns(config)
    jobs = build_jobs(config, data, settings)

    total = len(jobs) * settings["replications"]

    print("Validated series:", len(manifest))
    print("Research jobs:", len(jobs))
    print("Total replications:", f"{total:,}")
    print()

    rows = []
    diagnostics = []

    with ProcessPoolExecutor(
        max_workers=settings["workers"]
    ) as executor:

        futures = [
            executor.submit(run_job, job)
            for job in jobs
        ]

        for completed, future in enumerate(
            as_completed(futures), start=1
        ):

            summary, diagnostic = future.result()

            rows.extend(summary)
            diagnostics.append(diagnostic)

            elapsed = perf_counter() - started

            print(
                f"[{completed:02d}/{len(jobs)}] "
                f"{diagnostic['experiment']} | "
                f"{diagnostic['benchmark']:20s} | "
                f"{diagnostic['method']:10s} | "
                f"block={diagnostic['block_size']:3d} | "
                f"job={diagnostic['elapsed_seconds']:.2f}s | "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

    summary = pd.DataFrame(rows).sort_values(
        ["job_id", "metric"]
    )

    diagnostic_df = pd.DataFrame(
        diagnostics
    ).sort_values("job_id")

    tests = apply_multiple_testing(
        summary, significance
    )

    expected_jobs = len(jobs)

    if len(summary) != expected_jobs * 5:
        raise RuntimeError("Unexpected summary size")

    if len(tests) != expected_jobs * 3:
        raise RuntimeError("Unexpected hypothesis count")

    if len(diagnostic_df) != expected_jobs:
        raise RuntimeError("Unexpected diagnostic count")

    output = (
        Path(config["artifacts"]["directory"])
        / args.profile
    )

    output.mkdir(parents=True, exist_ok=True)

    summary.to_csv(
        output / "statistical_summary.csv",
        index=False,
    )

    diagnostic_df.to_csv(
        output / "bootstrap_diagnostics.csv",
        index=False,
    )

    tests.to_csv(
        output / "hypothesis_tests.csv",
        index=False,
    )

    elapsed = perf_counter() - started

    source_paths = [
        Path(__file__),
        Path("src/atr_quant_ml/risk/bootstrap.py"),
        Path("src/atr_quant_ml/risk/inference.py"),
        Path("src/atr_quant_ml/risk/robustness.py"),
        Path("src/atr_quant_ml/risk/data_integrity.py"),
    ]

    metadata = {
        "project": config["project"],
        "profile": args.profile,
        "settings": settings,
        "configuration": config,
        "configuration_sha256": file_hash(config_path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision_before_build_commit": git_revision(),
        "source_sha256": {
            str(path): file_hash(path)
            for path in source_paths
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "research_jobs": expected_jobs,
        "total_replications": total,
        "elapsed_seconds": elapsed,
        "replications_per_second": total / elapsed,
        "final_holdout_used": False,
        "ex_post_benchmarks": True,
        "inference_scope": "exploratory_conditional",
        "multiple_testing_families": {
            metric: int(tests["metric"].eq(metric).sum())
            for metric in TESTED_METRICS
        },
        "input_manifest": manifest,
        "data_integrity": integrity,
    }

    (output / "research_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("RESEARCH SUMMARY")
    print("=" * 76)

    print("Completed jobs:", len(diagnostic_df))
    print("Completed replications:", f"{total:,}")
    print("Statistical summary rows:", len(summary))
    print("Hypothesis tests:", len(tests))
    print(
        "Invalid statistic replicates:",
        int(summary["invalid_replications"].sum()),
    )
    print("Elapsed seconds:", round(elapsed, 2))
    print("Replications/second:", round(total / elapsed, 2))

    print("\nAdjusted hypothesis conclusions:")

    print(
        tests.groupby(
            ["metric", "conclusion"]
        ).size().to_string()
    )

    print("\nArtifacts:", output)

    if summary["invalid_replications"].sum() > 0:
        print("STATUS: COMPLETED WITH INVALID STATISTICS")
    else:
        print("STATUS: STATISTICAL ROBUSTNESS COMPLETED")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
