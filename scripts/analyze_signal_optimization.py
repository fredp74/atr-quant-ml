"""ATR Quant ML EXP004 historical signal optimization."""

import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from atr_quant_ml.signals import SignalPolicy

from atr_quant_ml.backtesting.calendar import (
    validate_execution_calendar,
)
from atr_quant_ml.backtesting.research_data import (
    load_research_dataset,
    sha256_file,
)
from atr_quant_ml.backtesting.optimization import (
    generate_policy_grid,
)
from atr_quant_ml.backtesting.policy import (
    run_policy_backtest,
)
from atr_quant_ml.backtesting.walk_forward import (
    run_walk_forward,
)


def clean_json(value):

    if isinstance(value, dict):
        return {
            key: clean_json(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]

    if value is pd.NA:
        return None

    if isinstance(value, np.generic):
        return clean_json(value.item())

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if isinstance(value, float):
        if not np.isfinite(value):
            return None

    return value


def fingerprint(paths):

    return {
        str(path): sha256_file(path)
        for path in sorted(paths)
    }


def validate_config(cfg):

    expected = [
        (cfg["project"]["experiment"], "EXP004"),
        (cfg["project"]["source_experiment"], "EXP003"),
        (cfg["data"]["expected_observations"], 7332),
        (cfg["data"]["execution_aligned"], True),
        (cfg["data"]["folds"], [1, 2, 3, 4, 5]),
        (cfg["research"]["model_retraining"], False),
        (cfg["research"]["final_holdout_used"], False),
        (cfg["research"]["inference_scope"], "exploratory"),
        (cfg["selection"]["objective"], "sharpe"),
        (cfg["selection"]["fallback"], "baseline"),
        (cfg["selection"]["require_cagr_improvement"], True),
        (cfg["selection"]["require_drawdown_improvement"], True),
        (cfg["selection"]["maximum_turnover_ratio"], 0.50),
        (cfg["selection"]["minimum_exposure"], 0.10),
        (cfg["selection"]["maximum_exposure"], 0.90),
        (cfg["walk_forward"]["method"], "expanding"),
        (cfg["walk_forward"]["initial_calibration_folds"], 1),
        (cfg["walk_forward"]["validation_folds"], [2, 3, 4, 5]),
        (cfg["walk_forward"]["calibration_return_gap"], 1),
        (cfg["walk_forward"]["continuous_execution"], True),
        (cfg["walk_forward"]["liquidate_at_fold_boundary"], False),
        (cfg["walk_forward"]["liquidate_at_final_boundary"], True),
        (cfg["execution"]["periods_per_year"], 252),
        (cfg["execution"]["commission_bps"], 5),
        (cfg["execution"]["slippage_bps"], 2),
        (cfg["execution"]["initial_capital"], 100000),
    ]

    for actual, required in expected:

        if actual != required:
            raise ValueError(
                f"Configuration mismatch: "
                f"{actual!r} != {required!r}"
            )

    expected_grid = {
        "entry_threshold": [0.55, 0.60, 0.65],
        "exit_threshold": [None, 0.40, 0.45, 0.50],
        "entry_confirmation": [1, 2, 3, 5],
        "exit_confirmation": [1, 2],
        "min_holding_period": [1, 5, 10, 21],
    }

    assert cfg["grid"] == expected_grid

    assert SignalPolicy(
        **cfg["baseline"]
    ) == SignalPolicy()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/signal_optimization_exp004.yaml",
    )

    parser.add_argument(
        "--preflight-only",
        action="store_true",
    )

    args = parser.parse_args()
    started = time.perf_counter()

    config_path = Path(args.config)

    cfg = yaml.safe_load(
        config_path.read_text(encoding="utf-8")
    )

    validate_config(cfg)

    execution = cfg["execution"]
    selection = cfg["selection"]
    wf = cfg["walk_forward"]

    kwargs = {
        "commission_bps": execution["commission_bps"],
        "slippage_bps": execution["slippage_bps"],
        "initial_capital": execution["initial_capital"],
    }

    print("=" * 72)
    print("ATR QUANT ML - EXP004")
    print("BUILD 011 - SIGNAL POLICY OPTIMIZATION")
    print("=" * 72)

    print("\n[1/6] Frozen inputs")

    root = Path(cfg["data"]["predictions"])

    prediction_paths = [
        root / f"fold_{fold}_predictions.csv"
        for fold in cfg["data"]["folds"]
    ]

    input_paths = [
        config_path,
        Path(cfg["data"]["reference"]),
        *prediction_paths,
    ]

    source_paths = [
        Path(__file__),
        *Path("src/atr_quant_ml/signals").glob("*.py"),
        *Path("src/atr_quant_ml/backtesting").glob("*.py"),
        *Path("src/atr_quant_ml/risk").glob("*.py"),
    ]

    input_manifest = fingerprint(input_paths)
    source_manifest = fingerprint(source_paths)

    dataset = load_research_dataset(cfg["data"])

    candidates = generate_policy_grid(cfg["grid"])
    baseline_policy = SignalPolicy(**cfg["baseline"])

    assert len(candidates) == 384
    assert baseline_policy in candidates

    validation_folds = wf["validation_folds"]

    print("Observations:", len(dataset))
    print("Candidate policies:", len(candidates))
    print("Validation folds:", validation_folds)

    print("\n[2/6] Historical preflight")

    calendar = pd.DatetimeIndex(pd.concat([
        pd.read_csv(
            path,
            usecols=["Date"],
            parse_dates=["Date"],
        )["Date"]
        for path in prediction_paths
    ], ignore_index=True))

    diagnostics = validate_execution_calendar(
        dataset,
        calendar,
    )

    for key, value in diagnostics.items():
        print(f"{key}: {value}")

    assert diagnostics["covered_executions"] == 7331
    assert diagnostics["terminal_exception"] is True

    assert dataset.index[-1] == pd.Timestamp(
        "2022-03-11"
    )

    assert dataset["source_date"].iloc[-1] == pd.Timestamp(
        "2022-03-10"
    )

    print("Prediction calendar alignment: PASS")

    reference = pd.read_csv(
        cfg["data"]["reference"],
        parse_dates=["Date"],
    ).set_index("Date")

    reproduced, full_metrics = run_policy_backtest(
        dataset["probability"],
        dataset["asset_return"],
        baseline_policy,
        **kwargs,
    )

    assert reproduced.index.equals(reference.index)

    for column in [
        "probability",
        "position",
        "asset_return",
        "turnover",
        "cost",
        "gross_return",
        "net_return",
        "equity",
        "drawdown",
    ]:

        np.testing.assert_allclose(
            reproduced[column],
            reference[column],
            rtol=1e-10,
            atol=1e-10,
        )

        print(f"{column:20s} PASS")

    assert full_metrics["turnover"] == 252

    print("Original baseline: PASS")

    print("\n===== EXECUTION FOLDS =====")

    for fold, group in dataset.groupby("fold"):

        print(
            f"Fold {fold}: {len(group)} rows | "
            f"{group.index.min().date()} -> "
            f"{group.index.max().date()}"
        )

    assert fingerprint(input_paths) == input_manifest
    assert fingerprint(source_paths) == source_manifest

    if args.preflight_only:

        print("\nSTATUS: EXP004 PREFLIGHT PASSED")
        return

    output = Path(cfg["artifacts"]["directory"])

    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}"
        )

    print("\n[3/6] Expanding walk-forward simulation")

    expected_evaluations = (
        len(candidates) * len(validation_folds)
    )

    print(
        "Calibration evaluations:",
        expected_evaluations,
        flush=True,
    )

    simulation_started = time.perf_counter()

    result = run_walk_forward(
        dataset=dataset,
        candidates=candidates,
        validation_folds=validation_folds,
        baseline_policy=baseline_policy,
        calibration_return_gap=wf[
            "calibration_return_gap"
        ],
        maximum_turnover_ratio=selection[
            "maximum_turnover_ratio"
        ],
        minimum_exposure=selection[
            "minimum_exposure"
        ],
        maximum_exposure=selection[
            "maximum_exposure"
        ],
        **kwargs,
    )

    simulation_seconds = (
        time.perf_counter() - simulation_started
    )

    print(
        f"Simulation completed: "
        f"{simulation_seconds:.2f} seconds"
    )

    print("\n[4/6] Research integrity checks")

    optimized = result["optimized_daily"]
    baseline = result["baseline_daily"]
    selections = result["selections"].copy()
    scores = result["calibration_scores"]

    expected_index = dataset.loc[
        dataset["fold"].isin(validation_folds)
    ].index

    assert optimized.index.equals(expected_index)
    assert baseline.index.equals(expected_index)

    assert len(selections) == 4
    assert len(scores) == expected_evaluations

    assert not scores.duplicated([
        "validation_fold",
        "candidate_id",
    ]).any()

    baseline_id = candidates.index(baseline_policy)

    for fold, group in scores.groupby(
        "validation_fold"
    ):

        assert len(group) == len(candidates)

        mask = selections["validation_fold"] == fold
        row = selections.loc[mask].iloc[0]

        assert group["eligible"].sum() == (
            row["eligible_count"]
        )

        assert group["selected"].sum() == (
            0 if row["fallback"] else 1
        )

        selected_id = (
            baseline_id
            if row["fallback"]
            else int(row["selected_candidate_id"])
        )

        selected_score = group.loc[
            group["candidate_id"] == selected_id
        ].iloc[0]

        baseline_score = group.loc[
            group["candidate_id"] == baseline_id
        ].iloc[0]

        if not row["fallback"]:
            assert selected_score["eligible"]
            assert selected_score["selected"]

        selections.loc[
            mask, "calibration_selected_exposure"
        ] = selected_score["market_exposure"]

        selections.loc[
            mask, "calibration_baseline_exposure"
        ] = baseline_score["market_exposure"]

    pd.testing.assert_series_equal(
        optimized["asset_return"],
        baseline["asset_return"],
    )

    for frame in [optimized, baseline]:

        assert np.isfinite(frame["net_return"]).all()
        assert (frame["net_return"] > -1).all()
        assert frame["position"].isin([0, 1]).all()
        assert np.isfinite(frame["equity"]).all()
        assert (frame["equity"] > 0).all()

    assert fingerprint(input_paths) == input_manifest
    assert fingerprint(source_paths) == source_manifest

    print("Validation coverage: PASS")
    print("Candidate coverage: PASS")
    print("Portfolio integrity: PASS")
    print("Input fingerprints: PASS")
    print("Source fingerprints: PASS")

    bm = result["baseline_metrics"]
    om = result["optimized_metrics"]

    summary = pd.DataFrame([
        {"strategy": "EXP003 Baseline", **bm},
        {"strategy": "EXP004 Optimized", **om},
    ])

    print("\n[5/6] Saving research artifacts")

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    staging = Path(tempfile.mkdtemp(
        prefix=".exp004-",
        dir=output.parent,
    ))

    try:

        dataset.to_csv(
            staging / "research_dataset.csv",
            index_label="Date",
        )

        optimized.to_csv(
            staging / "exp004_daily.csv",
            index_label="Date",
        )

        baseline.to_csv(
            staging / "exp003_baseline_daily.csv",
            index_label="Date",
        )

        selections.to_csv(
            staging / "selected_policies.csv",
            index=False,
        )

        scores.to_csv(
            staging / "calibration_scores.csv",
            index=False,
        )

        summary.to_csv(
            staging / "performance_summary.csv",
            index=False,
        )

        shutil.copyfile(
            config_path,
            staging / "research_config.yaml",
        )

        metadata = {
            "project": cfg["project"],
            "configuration": cfg,
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "git_revision_before_build_commit":
                subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    text=True,
                ).strip(),
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "input_sha256": input_manifest,
            "source_sha256": source_manifest,
            "calendar_diagnostics": diagnostics,
            "dataset_observations": len(dataset),
            "validation_observations": len(optimized),
            "validation_start": str(optimized.index[0]),
            "validation_end": str(optimized.index[-1]),
            "candidate_policies": len(candidates),
            "calibration_evaluations": len(scores),
            "validation_windows": len(selections),
            "fallback_windows": int(
                selections["fallback"].sum()
            ),
            "simulation_seconds": simulation_seconds,
            "elapsed_seconds":
                time.perf_counter() - started,
            "final_holdout_used": False,
            "model_retraining": False,
            "inference_scope": "exploratory",
            "baseline_full_metrics": full_metrics,
            "baseline_validation_metrics": bm,
            "optimized_validation_metrics": om,
        }

        (staging / "research_metadata.json").write_text(
            json.dumps(
                clean_json(metadata),
                indent=2,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )

        manifest = "\n".join(
            f"{sha256_file(path)}  {path.name}"
            for path in sorted(staging.iterdir())
            if path.is_file()
        ) + "\n"

        (staging / "SHA256SUMS.txt").write_bytes(
            manifest.encode("utf-8")
        )

        assert fingerprint(input_paths) == input_manifest
        assert fingerprint(source_paths) == source_manifest

        if output.exists():
            raise FileExistsError(output)

        staging.rename(output)

    finally:

        if staging.exists():
            shutil.rmtree(staging)

    print("\n[6/6] Research results")

    print("\n===== SELECTED POLICIES =====")

    print(selections.to_string(index=False))

    print("\n===== PERFORMANCE SUMMARY =====")

    print(summary.to_string(index=False))

    print("\n===== ECONOMIC DELTAS =====")

    if bm["turnover"] > 0:

        reduction = 100 * (
            1 - om["turnover"] / bm["turnover"]
        )

        print(
            f"Turnover reduction: {reduction:.4f}%"
        )

    for key in [
        "final_equity",
        "cagr",
        "sharpe",
        "max_drawdown",
        "market_exposure",
    ]:

        left = om.get(key)
        right = bm.get(key)

        if left is not None and right is not None:

            print(
                f"{key:24s} "
                f"{left - right:+.8f}"
            )

    print("\n===== RESEARCH INTEGRITY =====")
    print("Calibration evaluations:", len(scores))
    print("Validation windows:", len(selections))
    print("Final holdout used: FALSE")
    print("Model retraining: FALSE")
    print("Output:", output)

    print(
        "Elapsed seconds:",
        round(time.perf_counter() - started, 2),
    )

    print("\nSTATUS: EXP004 HISTORICAL SIMULATION PASSED")


if __name__ == "__main__":
    main()
