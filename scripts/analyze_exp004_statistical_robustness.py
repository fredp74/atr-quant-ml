"""EXP004 paired block bootstrap statistical research."""

import argparse
import hashlib
import json
import multiprocessing
import platform
import shutil
import subprocess
import tempfile
import time

from concurrent.futures import (
    ProcessPoolExecutor,
    as_completed,
)
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from atr_quant_ml.risk.robustness import (
    bootstrap_distribution,
    summarize_distribution,
)

from atr_quant_ml.risk.inference import (
    paired_statistics,
    holm_adjust,
)


PROFILES = {
    "smoke": {
        "replications": 100,
        "workers": 1,
        "batch_size": 64,
    },
    "research": {
        "replications": 1000,
        "workers": 4,
        "batch_size": 128,
    },
    "full": {
        "replications": 10000,
        "workers": 8,
        "batch_size": 256,
    },
}


METRICS = [
    "cagr_difference",
    "sharpe_difference",
    "annualized_mean_difference",
    "alpha",
    "beta",
]


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def verify_source(root):

    hashes = {}

    manifest = root / "SHA256SUMS.txt"

    for line in manifest.read_text(
        encoding="utf-8"
    ).splitlines():

        digest, filename = line.split(maxsplit=1)
        filename = filename.strip()

        actual = file_hash(root / filename)

        if actual != digest:
            raise ValueError(
                f"Source integrity failure: {filename}"
            )

        hashes[filename] = digest

    return hashes


def run_job(job):

    started = time.perf_counter()

    strategy = job["strategy"]
    benchmark = job["benchmark"]

    observed = paired_statistics(
        strategy,
        benchmark,
        periods_per_year=job["periods_per_year"],
        risk_free_rate=job["risk_free_rate"],
    )

    distribution = bootstrap_distribution(
        strategy,
        benchmark,
        method=job["method"],
        block_size=job["block_size"],
        replications=job["replications"],
        batch_size=job["batch_size"],
        seed=job["seed"],
        periods_per_year=job["periods_per_year"],
        risk_free_rate=job["risk_free_rate"],
    )

    rows = []

    for metric in METRICS:

        statistics = summarize_distribution(
            distribution[metric],
            observed[metric],
            confidence_level=job["confidence_level"],
            test=metric in job["test_metrics"],
        )

        rows.append({
            "job_id": job["job_id"],
            "benchmark": job["benchmark_name"],
            "method": job["method"],
            "block_size": job["block_size"],
            "seed": job["seed"],
            "metric": metric,
            **statistics,
        })

    elapsed = time.perf_counter() - started

    timing = {
        "job_id": job["job_id"],
        "benchmark": job["benchmark_name"],
        "method": job["method"],
        "block_size": job["block_size"],
        "replications": job["replications"],
        "elapsed_seconds": elapsed,
        "replications_per_second": (
            job["replications"] / elapsed
        ),
    }

    return rows, timing


def apply_multiple_testing(
    summary,
    metrics,
    significance_level,
):

    result = summary.copy()

    result["p_value_holm"] = np.nan
    result["conclusion"] = "not_tested"

    for metric in metrics:

        family = result["metric"].eq(metric)

        assert family.sum() == 48

        valid = (
            family
            & np.isfinite(result["p_value"])
        )

        result.loc[
            family, "conclusion"
        ] = "undefined"

        # Preserve the full planned family size.
        # Undefined tests receive p=1 for adjustment,
        # but are not reported as valid inference.
        pvalues = (
            result.loc[family, "p_value"]
            .fillna(1.0)
            .to_numpy(dtype=float)
        )

        adjusted = holm_adjust(pvalues)

        result.loc[
            family, "p_value_holm"
        ] = adjusted

        result.loc[
            family & ~valid, "p_value_holm"
        ] = np.nan

        result.loc[
            valid, "conclusion"
        ] = "inconclusive"

        significant = (
            valid
            & result["p_value_holm"].lt(
                significance_level
            )
        )

        result.loc[
            significant & result["observed"].gt(0),
            "conclusion",
        ] = "positive"

        result.loc[
            significant & result["observed"].lt(0),
            "conclusion",
        ] = "negative"

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default="smoke",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--config",
        default=(
            "configs/"
            "statistical_robustness_exp004.yaml"
        ),
    )

    args = parser.parse_args()

    started = time.perf_counter()

    config_path = Path(args.config)
    config_hash = file_hash(config_path)

    cfg = yaml.safe_load(
        config_path.read_text(encoding="utf-8")
    )

    settings = PROFILES[args.profile].copy()

    if args.profile == "full":
        settings["replications"] = (
            cfg["bootstrap"]["replications"]
        )

    if args.workers is not None:
        settings["workers"] = args.workers

    if settings["workers"] < 1:
        raise ValueError("Invalid worker count")

    assert cfg["project"]["experiment"] == "EXP004"
    assert cfg["research"]["final_holdout_used"] is False
    assert cfg["research"]["model_retraining"] is False

    root = Path(cfg["data"]["directory"])

    source_hashes = verify_source(root)

    source_paths = [
        Path(__file__),
        *Path("src/atr_quant_ml/risk").glob("*.py"),
    ]

    source_code_hashes = {
        str(path): file_hash(path)
        for path in source_paths
    }

    output = (
        Path(cfg["artifacts"]["directory"])
        / args.profile
    )

    if output.exists():
        raise FileExistsError(output)

    returns = pd.read_csv(
        root / cfg["data"]["returns"],
        parse_dates=["Date"],
    ).set_index("Date")

    strategy_name = cfg["data"]["strategy"]
    benchmarks = cfg["data"]["benchmarks"]

    expected = [strategy_name, *benchmarks]

    assert len(returns) == 6824
    assert len(expected) == 9
    assert len(set(expected)) == 9
    assert set(returns.columns) == set(expected)

    assert returns.index.is_unique
    assert returns.index.is_monotonic_increasing
    assert not returns.index.hasnans
    assert np.isfinite(returns.to_numpy()).all()
    assert (returns > -1).all().all()

    assert returns.index[0] == pd.Timestamp(
        "1995-02-03"
    )

    assert returns.index[-1] == pd.Timestamp(
        "2022-03-11"
    )

    methods = cfg["bootstrap"]["methods"]
    blocks = cfg["bootstrap"]["block_sizes"]
    inference = cfg["inference"]

    assert methods == ["moving", "stationary"]
    assert blocks == [21, 63, 126]

    assert inference["metrics"] == [
        "cagr_difference",
        "sharpe_difference",
        "alpha",
    ]

    assert inference["correction"] == "holm"
    assert inference["correction_scope"] == "per_metric"

    strategy = returns[strategy_name].to_numpy(
        dtype=float
    )

    jobs = []

    for benchmark_name in benchmarks:

        benchmark = returns[
            benchmark_name
        ].to_numpy(dtype=float)

        for method_id, method in enumerate(methods):

            for block_id, block in enumerate(blocks):

                # Common random numbers across benchmarks.
                seed = int(
                    cfg["bootstrap"]["seed"]
                    + method_id * 100
                    + block_id
                )

                jobs.append({
                    "job_id": len(jobs),
                    "benchmark_name": benchmark_name,
                    "strategy": strategy,
                    "benchmark": benchmark,
                    "method": method,
                    "block_size": block,
                    "seed": seed,
                    "replications": settings["replications"],
                    "batch_size": settings["batch_size"],
                    "confidence_level": cfg[
                        "bootstrap"
                    ]["confidence_level"],
                    "periods_per_year": inference[
                        "periods_per_year"
                    ],
                    "risk_free_rate": inference[
                        "risk_free_rate"
                    ],
                    "test_metrics": inference["metrics"],
                })

    assert len(jobs) == 48

    total = (
        len(jobs) * settings["replications"]
    )

    print("=" * 72)
    print("ATR QUANT ML - EXP004")
    print("BUILD 011 G - STATISTICAL ROBUSTNESS")
    print("=" * 72)

    print("Profile:", args.profile)
    print("Workers:", settings["workers"])
    print("Observations:", len(returns))
    print("Configurations:", len(jobs))
    print("Total replications:", f"{total:,}")
    print("Source integrity: PASS")

    rows = []
    timings = []

    simulation_started = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=settings["workers"]
    ) as executor:

        futures = [
            executor.submit(run_job, job)
            for job in jobs
        ]

        for completed, future in enumerate(
            as_completed(futures),
            start=1,
        ):

            result, timing = future.result()

            rows.extend(result)
            timings.append(timing)

            elapsed = (
                time.perf_counter()
                - simulation_started
            )

            progress = completed / len(jobs)

            eta = (
                elapsed / progress - elapsed
            )

            print(
                f"[{completed:02d}/{len(jobs)}] "
                f"{timing['benchmark']:24s} "
                f"{timing['method']:10s} "
                f"block={timing['block_size']:3d} "
                f"| {progress:6.1%} "
                f"| ETA {eta:6.1f}s",
                flush=True,
            )

    simulation_seconds = (
        time.perf_counter() - simulation_started
    )

    summary = pd.DataFrame(rows).sort_values(
        ["job_id", "metric"]
    ).reset_index(drop=True)

    timing_frame = pd.DataFrame(
        timings
    ).sort_values("job_id")

    assert len(summary) == 240
    assert len(timing_frame) == 48

    assert not summary.duplicated([
        "benchmark",
        "method",
        "block_size",
        "metric",
    ]).any()

    assert summary["replications"].eq(
        settings["replications"]
    ).all()

    assert (
        summary["valid_replications"]
        + summary["invalid_replications"]
    ).eq(summary["replications"]).all()

    summary = apply_multiple_testing(
        summary,
        inference["metrics"],
        inference["significance_level"],
    )

    tests = summary.loc[
        summary["metric"].isin(
            inference["metrics"]
        )
    ].copy()

    assert len(tests) == 144

    reference = summary.loc[
        summary["method"].eq(
            inference["reference_method"]
        )
        & summary["block_size"].eq(
            inference["reference_block_size"]
        )
    ].copy()

    assert len(reference) == 40

    invalid = int(
        summary["invalid_replications"].sum()
    )

    undefined = int(
        tests["p_value"].isna().sum()
    )

    assert verify_source(root) == source_hashes
    assert file_hash(config_path) == config_hash

    for path in source_paths:

        assert file_hash(path) == (
            source_code_hashes[str(path)]
        )

    metadata = {
        "experiment": "EXP004",
        "build": "011",
        "profile": args.profile,
        "settings": settings,
        "configuration": cfg,
        "configuration_sha256": config_hash,
        "observations": len(returns),
        "configurations": len(jobs),
        "total_replications": total,
        "statistics": len(summary),
        "hypotheses": len(tests),
        "invalid_statistic_replications": invalid,
        "undefined_hypotheses": undefined,
        "simulation_seconds": simulation_seconds,
        "replications_per_second": (
            total / simulation_seconds
        ),
        "source_sha256": source_hashes,
        "source_code_sha256": source_code_hashes,
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "inference_scope": "exploratory",
        "selection_bias_adjusted": False,
        "final_holdout_used": False,
        "model_retraining": False,
    }

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    staging = Path(tempfile.mkdtemp(
        prefix=".exp004-bootstrap-",
        dir=output.parent,
    ))

    try:

        summary.to_csv(
            staging / "bootstrap_summary.csv",
            index=False,
        )

        tests.to_csv(
            staging / "hypothesis_tests.csv",
            index=False,
        )

        reference.to_csv(
            staging / "reference_configuration.csv",
            index=False,
        )

        timing_frame.to_csv(
            staging / "execution_timings.csv",
            index=False,
        )

        shutil.copyfile(
            config_path,
            staging / "research_config.yaml",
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
            f"{file_hash(path)}  {path.name}"
            for path in sorted(staging.iterdir())
            if path.is_file()
        ) + "\n"

        (staging / "SHA256SUMS.txt").write_bytes(
            manifest.encode("utf-8")
        )

        assert verify_source(root) == source_hashes
        assert file_hash(config_path) == config_hash

        for path in source_paths:

            assert file_hash(path) == (
                source_code_hashes[str(path)]
            )

        if output.exists():
            raise FileExistsError(output)

        staging.rename(output)

    finally:

        if staging.exists():
            shutil.rmtree(staging)

    columns = [
        "benchmark",
        "metric",
        "observed",
        "ci_lower",
        "ci_upper",
        "positive_fraction",
        "p_value",
        "p_value_holm",
        "conclusion",
    ]

    print("\n===== REFERENCE CONFIGURATION =====")

    print(
        reference.loc[
            reference["metric"].isin(
                inference["metrics"]
            ),
            columns,
        ].to_string(index=False)
    )

    print("\n===== HYPOTHESIS CONCLUSIONS =====")

    print(
        tests.groupby([
            "metric",
            "conclusion",
        ]).size().to_string()
    )

    print("\n===== RESEARCH INTEGRITY =====")
    print("Configurations:", len(jobs))
    print("Completed replications:", f"{total:,}")
    print("Statistics:", len(summary))
    print("Hypotheses:", len(tests))
    print("Invalid statistic replications:", invalid)
    print("Undefined hypotheses:", undefined)
    print("Source integrity: PASS")

    print(
        "Simulation seconds:",
        round(simulation_seconds, 3),
    )

    print(
        "Replications/second:",
        round(total / simulation_seconds, 2),
    )

    print(
        "Elapsed seconds:",
        round(time.perf_counter() - started, 3),
    )

    print("Output:", output)

    if invalid or undefined:

        raise RuntimeError(
            "Undefined bootstrap statistics detected. "
            "Diagnostic archive preserved."
        )

    print(
        "\nSTATUS: EXP004 STATISTICAL "
        f"{args.profile.upper()} PASSED"
    )


if __name__ == "__main__":

    multiprocessing.freeze_support()

    main()
