"""ATR Quant ML | BUILD 014 | EXP007.

Frozen reserved historical holdout evaluation.
AlgoTradingResearch.com
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

from atr_quant_ml.data import download_ohlcv
from atr_quant_ml.data.targets import build_targets
from atr_quant_ml.features import build_stationary_features
from atr_quant_ml.models.persistence import load_model
from atr_quant_ml.validation.metrics import classification_metrics
from atr_quant_ml.backtesting.final_holdout import (
    build_execution_frame,
    evaluate_portfolios,
    evaluate_inference,
)


CONFIG = Path("configs/final_holdout_exp007.yaml")
PROTOCOL = Path("docs/protocols/EXP007_protocol.sha256")
IMPLEMENTATION = Path(
    "docs/protocols/EXP007_implementation.sha256"
)


def verify_manifest(path, cwd=None):
    subprocess.run(
        ["sha256sum", "-c", str(path)],
        cwd=cwd,
        check=True,
    )


def write_manifest(directory):
    files = sorted(
        p for p in directory.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS.txt"
    )

    with (directory / "SHA256SUMS.txt").open(
        "x", encoding="utf-8", newline="\n"
    ) as f:
        for path in files:
            digest = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            name = path.relative_to(directory).as_posix()
            f.write(f"{digest}  {name}\n")


def generate_predictions(
    raw, trainer, logistic, metadata, boundary
):
    features = build_stationary_features(
        raw,
        volume_reference=metadata["feature_config"][
            "volume_reference"
        ],
    )

    columns = metadata["features"]

    if list(features.columns) != columns:
        raise ValueError("Feature schema mismatch")

    x = features[columns].to_numpy()

    sequence_length = trainer.sequence_length

    lstm = np.asarray(
        trainer.predict_proba(x)
    ).reshape(-1)

    index = features.index[sequence_length - 1:]

    if len(lstm) != len(index):
        raise ValueError("LSTM prediction alignment mismatch")

    historical = metadata["historical_probability"]

    result = pd.DataFrame({
        "lstm": lstm,
        "logistic": logistic.predict_proba(
            x[sequence_length - 1:]
        )[:, 1],
        "historical": historical,
        "majority": float(historical >= 0.5),
    }, index=index)

    result = result.loc[result.index >= boundary].copy()

    if result.empty:
        raise ValueError("No holdout predictions")

    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Invalid model predictions")

    if not result.apply(
        lambda p: p.between(0, 1).all()
    ).all():
        raise ValueError("Probabilities outside [0, 1]")

    return result


def evaluate_predictions(predictions, raw, horizon):
    targets = build_targets(raw, horizon=horizon)

    joined = predictions.join(targets)

    matured = joined.dropna(
        subset=["target", "label_end", "forward_return"]
    )

    if matured.empty:
        raise ValueError("No matured holdout labels")

    if matured["label_end"].max() > raw.index.max():
        raise ValueError("Unmatured target")

    rows = []

    for model in predictions.columns:
        rows.append({
            "model": model,
            **classification_metrics(
                matured["target"],
                matured[model],
            ),
        })

    return joined, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--evaluate-holdout",
        action="store_true",
    )

    args = parser.parse_args()

    if not args.evaluate_holdout:
        parser.error(
            "Explicit --evaluate-holdout authorization required"
        )

    verify_manifest(PROTOCOL)
    verify_manifest(IMPLEMENTATION)

    cfg = yaml.safe_load(
        CONFIG.read_text(encoding="utf-8")
    )

    root = Path(cfg["artifacts"]["directory"])

    development = root / "development"
    strategy = root / "strategy"
    output = root / "evaluation"

    verify_manifest("SHA256SUMS.txt", cwd=development)
    verify_manifest("SHA256SUMS.txt", cwd=strategy)

    if output.exists():
        raise FileExistsError(output)

    frozen = json.loads(
        (strategy / "frozen_strategy.json").read_text(
            encoding="utf-8"
        )
    )

    if frozen["selected_candidate_id"] != "A04_balanced":
        raise ValueError("Unexpected frozen strategy")

    if frozen["fallback"]:
        raise ValueError("Unexpected fallback")

    boundary = pd.Timestamp(
        cfg["data"]["holdout_start"]
    )

    end = pd.Timestamp(
        cfg["data"]["end_exclusive"]
    )

    torch.set_num_threads(4)

    trainer, metadata = load_model(
        development / "model",
        device="cpu",
    )

    logistic = joblib.load(
        development / "logistic.joblib"
    )

    if pd.Timestamp(metadata["last_label_end"]) >= boundary:
        raise ValueError("Training label crosses boundary")

    dev_raw = pd.read_csv(
        development / "development_ohlcv.csv",
        index_col=0,
        parse_dates=True,
        float_precision="round_trip",
    )

    if dev_raw.index.max() >= boundary:
        raise ValueError("Invalid development archive")

    output.mkdir(parents=True, exist_ok=False)

    print("===== HOLDOUT ACCESS AUTHORIZED =====")

    holdout_raw = download_ohlcv(
        symbol=cfg["data"]["prediction_symbol"],
        start=cfg["data"]["holdout_start"],
        end=cfg["data"]["end_exclusive"],
        interval=cfg["data"]["interval"],
    )

    market = download_ohlcv(
        symbol=cfg["data"]["execution_symbol"],
        start=cfg["data"]["execution_start"],
        end=cfg["data"]["end_exclusive"],
        interval=cfg["data"]["interval"],
    )

    if holdout_raw.index.min() < boundary:
        raise ValueError("Invalid holdout start")

    if holdout_raw.index.max() >= end:
        raise ValueError("Invalid holdout end")

    if market.index.max() >= end:
        raise ValueError("Invalid market end")

    if not dev_raw.columns.equals(holdout_raw.columns):
        raise ValueError("Source data schema mismatch")

    holdout_raw.to_csv(output / "holdout_gspc_ohlcv.csv")
    market.to_csv(output / "spy_ohlcv.csv")

    raw = pd.concat([dev_raw, holdout_raw])

    if not raw.index.is_unique:
        raise ValueError("Duplicate source timestamps")

    if not raw.index.is_monotonic_increasing:
        raise ValueError("Invalid source chronology")

    print("===== FROZEN MODEL PREDICTIONS =====")

    predictions = generate_predictions(
        raw,
        trainer,
        logistic,
        metadata,
        boundary,
    )

    prediction_table, predictive_metrics = (
        evaluate_predictions(
            predictions,
            raw,
            cfg["data"]["target_horizon"],
        )
    )

    prediction_table.to_csv(
        output / "holdout_predictions.csv"
    )

    predictive_metrics.to_csv(
        output / "predictive_metrics.csv",
        index=False,
    )

    print("===== EXECUTION ALIGNMENT =====")

    frame = build_execution_frame(
        market,
        predictions["lstm"],
        boundary,
    )

    frame.to_csv(output / "execution_frame.csv")

    execution = {
        key: cfg["portfolio"][key]
        for key in [
            "initial_capital",
            "commission_bps",
            "slippage_bps",
            "liquidate_final",
        ]
    }

    print("===== EIGHT FROZEN PORTFOLIOS =====")

    daily, metrics, paired = evaluate_portfolios(
        frame,
        frozen["development_matched_exposure"],
        execution,
    )

    daily_parts = []

    for name, result in daily.items():
        part = result.copy()
        part.insert(0, "strategy", name)
        daily_parts.append(part)

    pd.concat(daily_parts).to_csv(
        output / "daily_portfolios.csv"
    )

    metrics.to_csv(
        output / "portfolio_metrics.csv",
        index=False,
    )

    paired.to_csv(output / "paired_net_returns.csv")

    print("===== PRIMARY STATISTICAL INFERENCE =====")

    tests = evaluate_inference(
        paired,
        cfg["statistics"],
    )

    tests.to_csv(
        output / "primary_hypothesis_tests.csv",
        index=False,
    )

    required = tests.set_index("benchmark").loc[
        ["buy_and_hold", "development_exposure_matched"],
        "superiority",
    ]

    summary = {
        "build": "014",
        "experiment": "EXP007",
        "selected_candidate": frozen["selected_candidate_id"],
        "development_matched_exposure":
            frozen["development_matched_exposure"],
        "holdout_boundary": str(boundary),
        "end_exclusive": str(end),
        "prediction_start": str(predictions.index.min()),
        "prediction_end": str(predictions.index.max()),
        "prediction_observations": len(predictions),
        "matured_predictions": int(
            prediction_table["target"].notna().sum()
        ),
        "execution_start": str(frame.index.min()),
        "execution_end": str(frame.index.max()),
        "terminal_open": str(frame["return_end"].iloc[-1]),
        "execution_observations": len(frame),
        "portfolio_count": len(daily),
        "primary_hypotheses": len(tests),
        "bootstrap_replications":
            cfg["statistics"]["replications"],
        "testable_hypotheses": int(tests["testable"].sum()),
        "rejected_hypotheses": int(tests["reject_null"].sum()),
        "primary_objective_achieved": bool(required.all()),
        "holdout_evaluated": True,
        "model_retrained": False,
        "strategy_reselected": False,
        "holdout_optimized": False,
        "prospective_validation": False,
        "original_data_provenance_verified": False,
        "exp004_initial_state": "cash_cold_start",
        "regime_warmup": "full_spy_history",
    }

    (output / "metadata.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    verify_manifest(PROTOCOL)
    verify_manifest(IMPLEMENTATION)
    verify_manifest("SHA256SUMS.txt", cwd=development)
    verify_manifest("SHA256SUMS.txt", cwd=strategy)

    write_manifest(output)

    verify_manifest("SHA256SUMS.txt", cwd=output)

    print("===== PREDICTIVE RESULTS =====")
    print(predictive_metrics.to_string(index=False))

    print("===== ECONOMIC RESULTS =====")
    print(metrics.to_string(index=False))

    print("===== PRIMARY HYPOTHESES =====")
    print(tests.to_string(index=False))

    print("===== RESEARCH SUMMARY =====")
    print(json.dumps(summary, indent=2))

    print("STATUS: BUILD 014 B.3 HOLDOUT EVALUATED")


if __name__ == "__main__":
    main()
