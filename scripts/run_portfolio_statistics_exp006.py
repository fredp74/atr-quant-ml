"""EXP006 historical portfolio statistical robustness."""

from pathlib import Path
import hashlib
import json
import tempfile
import time

import numpy as np
import pandas as pd
import yaml

from atr_quant_ml.risk.portfolio_inference import (
    METRICS,
    portfolio_statistics,
    paired_deltas,
    bootstrap_portfolios,
    holm_adjust,
    summarize_distribution,
)

from prepare_regime_robustness import (
    prepare_research_inputs,
)

from analyze_regime_economics import source_snapshot

from atr_quant_ml.regimes.protocol import (
    load_effective_protocol,
    verify_protocol_integrity,
)

from run_portfolio_allocation_exp006 import (
    verify_protocol,
)


ROOT = Path(
    "artifacts/portfolio_allocation/EXP006"
)

CONFIG = Path(
    "configs/portfolio_statistics_exp006.yaml"
)

MANIFEST = Path(
    "docs/protocols/"
    "EXP006_statistical_protocol.sha256"
)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def verify_manifest(manifest, root):
    hashes = {}

    for line in manifest.read_text(
        encoding="utf-8"
    ).splitlines():

        digest, filename = line.split(maxsplit=1)
        path = root / filename.lstrip("*")

        if sha256(path) != digest:
            raise ValueError(
                f"Integrity failure: {path}"
            )

        hashes[path.as_posix()] = digest

    return hashes


def snapshots():
    previous, _ = load_effective_protocol()

    sources = source_snapshot(previous)

    assert len(sources) == 20

    verify_protocol_integrity()

    economic = verify_protocol()

    archive = verify_manifest(
        ROOT / "SHA256SUMS.txt",
        ROOT,
    )

    statistical = verify_manifest(
        MANIFEST, Path(".")
    )

    assert len(economic) == 5
    assert len(archive) == 6
    assert len(statistical) == 5

    return {
        "historical_sources": {
            Path(k).as_posix(): v
            for k, v in sources.items()
        },
        "economic_protocol": economic,
        "economic_archive": archive,
        "statistical_protocol": statistical,
    }


def load_returns(config):
    inputs = prepare_research_inputs()

    market = inputs.market
    frozen = inputs.strategies

    daily = pd.read_csv(
        ROOT / "daily_portfolios.csv",
        parse_dates=["Date"],
    )

    assert len(daily) == 177424

    assert not daily.duplicated(
        ["strategy", "Date"]
    ).any()

    primary = daily.loc[
        daily["strategy"].eq("A06_adaptive")
    ].set_index("Date")

    assert primary.index.equals(market.index)
    assert len(primary) == 6824

    np.testing.assert_allclose(
        primary["asset_return"],
        market["asset_return"],
        rtol=0,
        atol=1e-12,
    )

    np.testing.assert_array_equal(
        primary["fold"],
        market["fold"],
    )

    names = [
        config["comparisons"]["primary_strategy"],
        *config["comparisons"]["benchmarks"],
    ]

    returns = pd.DataFrame(
        index=primary.index
    )

    returns[names[0]] = primary["net_return"]

    for name in names[1:]:
        frame = frozen[name]

        assert frame.index.equals(primary.index)

        returns[name] = frame["net_return"]

    # Verify the four passive benchmarks against
    # their independently archived EXP006 series.
    for name in [
        "buy_and_hold",
        "passive_25",
        "passive_50",
        "passive_75",
    ]:
        reference = daily.loc[
            daily["strategy"].eq(name)
        ].set_index("Date")

        assert reference.index.equals(returns.index)

        np.testing.assert_allclose(
            returns[name],
            reference["net_return"],
            rtol=0,
            atol=1e-12,
        )

    values = returns.to_numpy(dtype=float)

    assert values.shape == (6824, 10)
    assert np.isfinite(values).all()
    assert (values > -1).all()

    # Independent parity with archived economic metrics.
    summary = pd.read_csv(
        ROOT / "portfolio_metrics.csv"
    ).set_index("strategy")

    observed = portfolio_statistics(values)

    for i, name in enumerate(names):
        if name in summary.index:
            np.testing.assert_allclose(
                observed[i, :2],
                summary.loc[
                    name, ["cagr", "sharpe"]
                ].to_numpy(dtype=float),
                rtol=0,
                atol=1e-10,
            )

    return returns, primary["fold"]


def stability_tables(returns, folds):
    values = returns.to_numpy(dtype=float)
    names = list(returns.columns)

    pooled = paired_deltas(values)

    fold_rows = []
    stability = []

    for fold in [2, 3, 4, 5]:
        mask = folds.to_numpy() == fold

        assert mask.sum() == 1706

        stats = portfolio_statistics(
            values[mask]
        )

        retained = paired_deltas(
            values[~mask]
        )

        for i, name in enumerate(names):
            fold_rows.append({
                "fold": fold,
                "strategy": name,
                "observations": int(mask.sum()),
                "annualized_geometric_return": stats[i, 0],
                "sharpe": stats[i, 1],
                "mean_daily_log_return": stats[i, 2],
                "net_log_return": np.log1p(
                    values[mask, i]
                ).sum(),
                "formal_inference": False,
            })

        for i, benchmark in enumerate(names[1:]):
            for j, metric in enumerate(METRICS):
                a = pooled[i, j]
                b = retained[i, j]

                defined = (
                    np.isfinite(a)
                    and np.isfinite(b)
                )

                stability.append({
                    "excluded_fold": fold,
                    "benchmark": benchmark,
                    "metric": metric,
                    "retained_observations": int(
                        (~mask).sum()
                    ),
                    "pooled_delta": a,
                    "retained_delta": b,
                    "sign_preserved": (
                        bool(np.sign(a) == np.sign(b))
                        if defined else None
                    ),
                    "formal_inference": False,
                })

    return (
        pd.DataFrame(fold_rows),
        pd.DataFrame(stability),
    )


def main():
    started = time.perf_counter()

    config = yaml.safe_load(
        CONFIG.read_text(encoding="utf-8")
    )

    settings = config["statistics"]

    before = snapshots()

    returns, folds = load_returns(config)

    print("Frozen input integrity: PASS")
    print("Passive benchmark parity: PASS")
    print("Economic metric parity: PASS")
    print("Observations:", len(returns))
    print("Aligned portfolios:", returns.shape[1])

    values = returns.to_numpy(dtype=float)

    benchmarks = list(returns.columns[1:])

    rows = []
    runtime = []

    job = 0

    for method in settings["methods"]:
        for block_size in settings["block_sizes"]:
            job += 1
            job_started = time.perf_counter()

            seed = settings["seed"] + job - 1

            observed, distribution = (
                bootstrap_portfolios(
                    values,
                    method,
                    block_size,
                    settings["replications"],
                    seed,
                    settings["periods_per_year"],
                )
            )

            family = []

            primary = (
                method == settings["primary_method"]
                and block_size
                == settings["primary_block_size"]
            )

            for i, benchmark in enumerate(benchmarks):
                for j, metric in enumerate(METRICS):
                    result = summarize_distribution(
                        observed[i, j],
                        distribution[:, i, j],
                        settings["confidence_level"],
                    )

                    family.append({
                        "method": method,
                        "block_size": block_size,
                        "seed": seed,
                        "primary_configuration": primary,
                        "strategy": "A06_adaptive",
                        "benchmark": benchmark,
                        "metric": metric,
                        **result,
                    })

            table = pd.DataFrame(family)

            assert len(table) == 27

            table["holm_input_p_value"] = (
                table["p_value"].fillna(1.0)
            )

            table["p_value_holm"] = holm_adjust(
                table["holm_input_p_value"]
            )

            table.loc[
                ~table["testable"],
                "p_value_holm",
            ] = np.nan

            table["reject_null"] = (
                table["p_value_holm"]
                <= settings["significance_level"]
            ).astype("boolean")

            table.loc[
                ~table["testable"],
                "reject_null",
            ] = pd.NA

            table["conclusion"] = np.select(
                [
                    ~table["testable"],
                    table["reject_null"].fillna(False)
                    & table["observed"].gt(0),
                    table["reject_null"].fillna(False)
                    & table["observed"].lt(0),
                ],
                [
                    "not_testable",
                    "outperformance",
                    "underperformance",
                ],
                default="inconclusive",
            )

            rows.append(table)

            elapsed = time.perf_counter() - job_started

            runtime.append({
                "method": method,
                "block_size": block_size,
                "seed": seed,
                "replications": settings["replications"],
                "seconds": elapsed,
            })

            print(
                f"[{job}/6] {method} {block_size}: "
                f"{elapsed:.3f}s | "
                f"testable={table['testable'].sum()} | "
                f"rejected={table['reject_null'].sum()}",
                flush=True,
            )

            del distribution

    tests = pd.concat(rows, ignore_index=True)

    primary = tests.loc[
        tests["primary_configuration"]
    ].copy()

    assert len(tests) == 162
    assert len(primary) == 27

    assert not tests.duplicated([
        "method",
        "block_size",
        "benchmark",
        "metric",
    ]).any()

    valid = tests["testable"]

    assert (
        tests.loc[valid, "p_value_holm"]
        >= tests.loc[valid, "p_value"] - 1e-15
    ).all()

    fold_metrics, stability = stability_tables(
        returns, folds
    )

    assert len(fold_metrics) == 40
    assert len(stability) == 108

    runtime = pd.DataFrame(runtime)

    assert runtime["replications"].sum() == 300000

    assert snapshots() == before

    output = Path(
        config["artifacts"]["directory"]
    )

    assert not output.exists()

    metadata = {
        "experiment": "EXP006",
        "build": "013",
        "observations": 6824,
        "portfolios": 10,
        "bootstrap_trajectories": 300000,
        "statistical_evaluations": 162,
        "primary_hypotheses": 27,
        "settings": settings,
        "research": config["research"],
        "formal_historical_inference_executed": True,
        "input_sha256": before,
        "elapsed_seconds": (
            time.perf_counter() - started
        ),
    }

    tables = {
        "hypothesis_tests.csv": tests,
        "primary_hypothesis_tests.csv": primary,
        "fold_metrics.csv": fold_metrics,
        "leave_one_fold_out.csv": stability,
        "runtime_summary.csv": runtime,
    }

    with tempfile.TemporaryDirectory(
        dir=output.parent
    ) as temporary:

        staging = Path(temporary) / "archive"
        staging.mkdir()

        for filename, table in tables.items():
            table.to_csv(
                staging / filename,
                index=False,
                float_format="%.17g",
                lineterminator="\n",
            )

        returns.to_csv(
            staging / "paired_net_returns.csv",
            float_format="%.17g",
            lineterminator="\n",
        )

        (staging / "metadata.json").write_text(
            json.dumps(
                metadata,
                indent=2,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        hashes = {
            p.name: sha256(p)
            for p in sorted(staging.iterdir())
        }

        manifest = staging / "SHA256SUMS.txt"

        manifest.write_text(
            "".join(
                f"{digest}  {name}\n"
                for name, digest in hashes.items()
            ),
            encoding="utf-8",
            newline="\n",
        )

        assert len(
            verify_manifest(manifest, staging)
        ) == 7

        staging.rename(output)

    print("\n===== PRIMARY STATISTICAL RESULTS =====")

    columns = [
        "benchmark",
        "metric",
        "observed",
        "ci_lower",
        "ci_upper",
        "p_value",
        "p_value_holm",
        "conclusion",
    ]

    print(
        primary[columns]
        .round(8)
        .to_string(index=False)
    )

    print("\n===== CONFIGURATION SUMMARY =====")

    print(
        tests.groupby([
            "method", "block_size", "conclusion"
        ]).size().to_string()
    )

    print("\n===== FOLD PERFORMANCE =====")

    print(
        fold_metrics.round(6).to_string(index=False)
    )

    print("\n===== LEAVE-ONE-FOLD-OUT =====")

    print(
        stability.groupby(
            ["metric", "sign_preserved"],
            dropna=False,
        ).size().to_string()
    )

    print("\n===== FINAL VALIDATION =====")
    print("Bootstrap trajectories: 300000")
    print("Statistical evaluations: 162")
    print("Primary hypotheses: 27")
    print("Fold metric rows: 40")
    print("Leave-one-fold-out rows: 108")
    print("Source integrity: PASS")
    print("Protocol integrity: PASS")
    print("Archive integrity: PASS")
    print("Final holdout used: NO")
    print("Independent confirmation: NO")
    print("Research scope: EXPLORATORY")

    print(
        "Elapsed seconds:",
        round(time.perf_counter() - started, 3),
    )

    print(
        "STATUS: EXP006 STATISTICAL ROBUSTNESS PASSED"
    )


if __name__ == "__main__":
    main()
