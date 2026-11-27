"""Full EXP005 regime-conditioned statistical experiment.

ATR Quant ML - BUILD 012 J.6.3.
AlgoTradingResearch.
"""

import argparse
import gc
import hashlib
import json
import platform
import tempfile

from datetime import datetime, timezone
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from threadpoolctl import (
    threadpool_limits,
    threadpool_info,
)

from prepare_regime_robustness import (
    prepare_research_inputs,
)

from analyze_regime_economics import (
    source_snapshot,
)

from atr_quant_ml.regimes.protocol import (
    verify_protocol_integrity,
)

from atr_quant_ml.regimes.simulation import (
    simulate_regime_bootstrap,
)

from atr_quant_ml.regimes.inference import (
    summarize_regime_distribution,
)

from atr_quant_ml.regimes.multiple_testing import (
    HYPOTHESIS_KEYS,
    adjust_regime_hypotheses,
)

from atr_quant_ml.regimes.stability import (
    analyze_fold_stability,
)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:

        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def protocol_snapshot():

    return {
        Path(path).as_posix(): sha256(path)
        for path in sorted(
            verify_protocol_integrity()
        )
    }


def json_safe(value):

    if isinstance(value, dict):

        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (tuple, list)):

        return [
            json_safe(item)
            for item in value
        ]

    if isinstance(value, Path):

        return value.as_posix()

    if isinstance(value, np.generic):

        return json_safe(value.item())

    return value


def validate_hypothesis_universe(
    frame,
    data,
):

    expected = set(
        data.hypotheses[
            HYPOTHESIS_KEYS
        ].itertuples(
            index=False,
            name=None,
        )
    )

    actual = set(
        frame[
            HYPOTHESIS_KEYS
        ].itertuples(
            index=False,
            name=None,
        )
    )

    assert len(frame) == len(expected)
    assert actual == expected

    assert not frame.duplicated(
        HYPOTHESIS_KEYS
    ).any()

    reference = data.hypotheses.copy()

    reference["expected_observed"] = (
        data.expected_deltas.reshape(-1)
    )

    comparison = frame.merge(
        reference,
        on=HYPOTHESIS_KEYS,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    assert (
        comparison["_merge"] == "both"
    ).all()

    np.testing.assert_allclose(
        comparison["observed"],
        comparison["expected_observed"],
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )


def validate_inference(
    frame,
    replications,
):

    assert (
        frame["replications"] == replications
    ).all()

    assert (
        frame["valid_replications"]
        + frame["invalid_replications"]
        == replications
    ).all()

    testable = frame["testable"]

    valid = frame.loc[testable]

    invalid = frame.loc[~testable]

    assert (
        valid["invalid_replications"] == 0
    ).all()

    assert np.isfinite(
        valid["observed"]
    ).all()

    assert np.isfinite(
        valid["p_value"]
    ).all()

    assert (
        valid["p_value"]
        >= 1 / (replications + 1) - 1e-15
    ).all()

    assert (
        valid["p_value"] <= 1
    ).all()

    assert (
        valid["ci_lower"]
        <= valid["ci_upper"]
    ).all()

    assert invalid["p_value"].isna().all()

    assert invalid["ci_lower"].isna().all()

    assert invalid["ci_upper"].isna().all()

    assert (
        frame["absent_regime_replications"] >= 0
    ).all()

    assert (
        frame["absent_regime_replications"]
        <= replications
    ).all()


def validate_adjustment(
    frame,
    settings,
):

    assert len(frame) == settings[
        "expected_total_evaluations"
    ]

    assert not frame.duplicated([
        "method",
        "block_size",
        *HYPOTHESIS_KEYS,
    ]).any()

    testable = frame["testable"]

    valid = frame.loc[testable]

    invalid = frame.loc[~testable]

    assert np.isfinite(
        valid["p_value_holm"]
    ).all()

    assert (
        valid["p_value_holm"]
        >= valid["p_value"] - 1e-12
    ).all()

    assert (
        valid["p_value_holm"] <= 1
    ).all()

    expected_rejection = (
        valid["p_value_holm"]
        <= settings["significance_level"]
    )

    np.testing.assert_array_equal(
        valid["reject_null"].to_numpy(
            dtype=bool
        ),
        expected_rejection.to_numpy(
            dtype=bool
        ),
    )

    assert invalid["p_value_holm"].isna().all()

    assert invalid["reject_null"].isna().all()

    assert (
        invalid["holm_input_p_value"] == 1
    ).all()

    assert (
        invalid["conclusion"] == "not_testable"
    ).all()

    assert (
        frame["family_size"]
        == settings["expected_primary_hypotheses"]
    ).all()

    assert frame[
        "primary_configuration"
    ].sum() == settings[
        "expected_primary_hypotheses"
    ]

    rejected = valid.loc[
        valid["reject_null"].astype(bool)
    ]

    assert (
        rejected.loc[
            rejected["observed"] > 0,
            "conclusion",
        ] == "outperformance"
    ).all()

    assert (
        rejected.loc[
            rejected["observed"] < 0,
            "conclusion",
        ] == "underperformance"
    ).all()

    assert not (
        rejected["observed"] == 0
    ).any()


def configuration_summary(frame):

    rows = []

    for (method, block), group in frame.groupby(
        ["method", "block_size"],
        sort=False,
    ):

        counts = group[
            "conclusion"
        ].value_counts()

        rows.append({
            "method": method,
            "block_size": int(block),
            "primary_configuration": bool(
                group[
                    "primary_configuration"
                ].all()
            ),
            "hypotheses": len(group),
            "testable": int(
                group["testable"].sum()
            ),
            "not_testable": int(
                counts.get("not_testable", 0)
            ),
            "outperformance": int(
                counts.get("outperformance", 0)
            ),
            "underperformance": int(
                counts.get("underperformance", 0)
            ),
            "inconclusive": int(
                counts.get("inconclusive", 0)
            ),
            "rejected": int(
                group["reject_null"].sum()
            ),
            "minimum_raw_p_value": (
                group["p_value"].min()
            ),
            "minimum_holm_p_value": (
                group["p_value_holm"].min()
            ),
        })

    result = pd.DataFrame(rows)

    assert (
        result["testable"]
        + result["not_testable"]
        == result["hypotheses"]
    ).all()

    assert (
        result["outperformance"]
        + result["underperformance"]
        + result["inconclusive"]
        + result["not_testable"]
        == result["hypotheses"]
    ).all()

    return result


def write_archive(
    output,
    tables,
    metadata,
):

    output = Path(output)

    if output.exists():

        raise FileExistsError(
            f"Archive already exists: {output}"
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".exp005_",
        dir=output.parent,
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

        (staging / "metadata.json").write_text(
            json.dumps(
                json_safe(metadata),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
            newline="\n",
        )

        files = sorted(
            path for path in staging.iterdir()
            if path.is_file()
        )

        manifest = staging / "SHA256SUMS"

        manifest.write_text(
            "".join(
                f"{sha256(path)}  {path.name}\n"
                for path in files
            ),
            encoding="utf-8",
            newline="\n",
        )

        for line in manifest.read_text(
            encoding="utf-8"
        ).splitlines():

            expected, filename = line.split(
                "  ", 1
            )

            assert sha256(
                staging / filename
            ) == expected

        staging.rename(output)

    print(
        "Archive files:",
        len(list(output.iterdir())),
        flush=True,
    )

    print(
        "Archive directory:",
        output,
        flush=True,
    )


def main():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--validate-only",
        action="store_true",
    )

    mode.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    started = perf_counter()

    protocol_before = protocol_snapshot()

    data = prepare_research_inputs()

    settings = data.config[
        "statistical_robustness"
    ]

    sources_before = source_snapshot(
        data.config
    )

    assert len(sources_before) == 20

    output = Path(
        settings["artifacts_directory"]
    )

    if output.exists():

        raise FileExistsError(
            f"Archive already exists: {output}"
        )

    configurations = list(product(
        settings["methods"],
        settings["block_sizes"],
    ))

    assert len(configurations) == 6

    assert len(set(configurations)) == 6

    assert settings["replications"] == 50000

    assert (
        len(configurations)
        * settings["replications"]
        == settings["expected_bootstrap_trajectories"]
    )

    print("===== EXP005 RESEARCH PLAN =====")

    print("Observations:", len(data.market))
    print("Strategies:", len(data.strategy_names))
    print("Eligible regimes:", len(data.regime_labels))
    print("Hypotheses:", len(data.hypotheses))
    print("Configurations:", configurations)
    print("Replications:", settings["replications"])
    print("BLAS threads:", data.runtime["blas_threads"])
    print("Output:", output)

    stability, contributions = analyze_fold_stability(
        returns=data.returns,
        positions=data.positions,
        masks=data.masks,
        folds=data.folds,
        regime_labels=data.regime_labels,
        strategy_names=data.strategy_names,
        validation_folds=settings[
            "validation_folds"
        ],
        minimum_observations=settings[
            "minimum_regime_observations"
        ],
        periods_per_year=settings[
            "periods_per_year"
        ],
    )

    assert len(stability) == 2112

    assert len(contributions) == 792

    assert not stability[
        "formal_inference"
    ].any()

    if args.validate_only:

        assert protocol_snapshot() == protocol_before

        assert source_snapshot(
            data.config
        ) == sources_before

        print("Frozen sources: PASS")
        print("Protocol integrity: PASS")
        print("Research plan: PASS")
        print("Stability integration: PASS")
        print("Historical bootstrap executed: NO")
        print("Archive created: NO")

        print(
            "STATUS: BUILD 012 J.6.3 RUNNER VALIDATION PASSED"
        )

        return

    frames = []

    runtime_rows = []

    trajectories = 0

    with threadpool_limits(
        limits=data.runtime["blas_threads"],
        user_api="blas",
    ):

        blas_info = threadpool_info()

        for number, (method, block) in enumerate(
            configurations,
            start=1,
        ):

            print(
                f"\n===== CONFIGURATION "
                f"{number}/6 =====",
                flush=True,
            )

            print(
                f"Method={method} "
                f"Block={block} "
                f"Replications={settings['replications']}",
                flush=True,
            )

            configuration_started = perf_counter()

            distribution = simulate_regime_bootstrap(
                data.engine,
                method=method,
                block_size=block,
                replications=settings[
                    "replications"
                ],
                batch_size=settings[
                    "batch_size"
                ],
                seed=settings["seed"],
            )

            np.testing.assert_allclose(
                distribution.observed,
                data.expected_deltas,
                rtol=1e-10,
                atol=1e-12,
                equal_nan=True,
            )

            frame = summarize_regime_distribution(
                distribution,
                data.regime_labels,
                data.strategy_names[1:],
                active_strategy=data.strategy_names[0],
                confidence_level=settings[
                    "confidence_level"
                ],
            )

            validate_hypothesis_universe(
                frame,
                data,
            )

            validate_inference(
                frame,
                settings["replications"],
            )

            frames.append(frame)

            trajectories += distribution.replications

            elapsed = (
                perf_counter()
                - configuration_started
            )

            runtime_rows.append({
                "method": method,
                "block_size": block,
                "replications": distribution.replications,
                "simulation_seconds": (
                    distribution.elapsed_seconds
                ),
                "total_seconds": elapsed,
                "distribution_bytes": (
                    distribution.samples.nbytes
                ),
                "testable": int(
                    frame["testable"].sum()
                ),
                "not_testable": int(
                    (~frame["testable"]).sum()
                ),
            })

            print(
                "Hypotheses:",
                len(frame),
                flush=True,
            )

            print(
                "Testable:",
                int(frame["testable"].sum()),
                flush=True,
            )

            print(
                "Not testable:",
                int((~frame["testable"]).sum()),
                flush=True,
            )

            print(
                f"Elapsed: {elapsed:.3f} seconds",
                flush=True,
            )

            print(
                "Completed trajectories:",
                trajectories,
                flush=True,
            )

            del distribution

            gc.collect()

    assert trajectories == settings[
        "expected_bootstrap_trajectories"
    ]

    raw = pd.concat(
        frames,
        ignore_index=True,
    )

    adjusted = adjust_regime_hypotheses(
        raw,
        family_size=settings[
            "expected_primary_hypotheses"
        ],
        alpha=settings[
            "significance_level"
        ],
        primary_method=settings[
            "primary_method"
        ],
        primary_block_size=settings[
            "primary_block_size"
        ],
    )

    validate_adjustment(
        adjusted,
        settings,
    )

    primary = adjusted.loc[
        adjusted["primary_configuration"]
    ].copy()

    summary = configuration_summary(
        adjusted
    )

    assert len(summary) == 6

    assert len(primary) == 528

    assert protocol_snapshot() == protocol_before

    assert source_snapshot(
        data.config
    ) == sources_before

    elapsed = perf_counter() - started

    metadata = {
        "project": "ATR Quant ML",
        "organization": "AlgoTradingResearch",
        "build": "012",
        "experiment": "EXP005",
        "source_experiment": "EXP004",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            package: version(package)
            for package in [
                "numpy",
                "pandas",
                "scipy",
                "threadpoolctl",
            ]
        },
        "observations": len(data.market),
        "start": str(data.market.index.min()),
        "end": str(data.market.index.max()),
        "strategies": data.strategy_names,
        "regime_labels": data.regime_labels,
        "statistical_settings": settings,
        "runtime_settings": data.runtime,
        "blas_info": blas_info,
        "protocol_sha256": protocol_before,
        "source_sha256": sources_before,
        "bootstrap_trajectories": trajectories,
        "statistical_evaluations": len(adjusted),
        "primary_hypotheses": len(primary),
        "elapsed_seconds_before_archive": elapsed,
        "formal_historical_inference_executed": True,
        "model_retraining": False,
        "strategy_recalculation": False,
        "portfolio_optimization": False,
        "new_market_download": False,
        "final_holdout_used": False,
        "independent_confirmation": False,
        "inference_scope": "exploratory",
    }

    tables = {
        "hypothesis_universe.csv": data.hypotheses,
        "bootstrap_inference.csv": raw,
        "hypothesis_tests.csv": adjusted,
        "primary_hypothesis_tests.csv": primary,
        "configuration_summary.csv": summary,
        "leave_one_fold_out.csv": stability,
        "fold_contributions.csv": contributions,
        "runtime_summary.csv": pd.DataFrame(
            runtime_rows
        ),
    }

    write_archive(
        output,
        tables,
        metadata,
    )

    print("\n===== CONFIGURATION SUMMARY =====")

    print(
        summary.to_string(index=False)
    )

    print("\n===== PRIMARY CONFIGURATION =====")

    print(
        primary["conclusion"]
        .value_counts()
        .to_string()
    )

    print("\n===== PRIMARY REJECTIONS =====")

    rejected = primary.loc[
        primary["reject_null"].fillna(False)
    ]

    if rejected.empty:

        print("No rejected hypotheses.")

    else:

        print(
            rejected[[
                "dimension",
                "regime",
                "benchmark",
                "metric",
                "observed",
                "p_value",
                "p_value_holm",
                "conclusion",
            ]].to_string(index=False)
        )

    print("\n===== EXP005 VALIDATION =====")

    print("Bootstrap trajectories:", trajectories)
    print("Statistical evaluations:", len(adjusted))
    print("Primary hypotheses:", len(primary))
    print("Stability evaluations:", len(stability))
    print("Fold contributions:", len(contributions))

    print("Source integrity: PASS")
    print("Protocol integrity: PASS")
    print("Hypothesis universe: PASS")
    print("Holm correction: PASS")
    print("Archive integrity: PASS")

    print("Model retraining: NO")
    print("Strategy recalculation: NO")
    print("Portfolio optimization: NO")
    print("Final holdout accessed: NO")
    print("Independent confirmation: NO")

    print(
        f"Total elapsed seconds: "
        f"{perf_counter() - started:.3f}"
    )

    print(
        "STATUS: BUILD 012 J.6.4 HISTORICAL EXPERIMENT PASSED"
    )


if __name__ == "__main__":

    main()
