"""ATR Quant ML - BUILD 014 - EXP007.

Development-only model training.
AlgoTradingResearch.com
"""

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
from atr_quant_ml.models.logistic import build_logistic_model
from atr_quant_ml.models.persistence import save_model
from atr_quant_ml.training import LSTMTrainer
from atr_quant_ml.validation import holdout_split


def main():
    subprocess.run(
        ["sha256sum", "-c",
         "docs/protocols/EXP007_protocol.sha256"],
        check=True,
    )

    cfg = yaml.safe_load(
        Path("configs/final_holdout_exp007.yaml").read_text(
            encoding="utf-8"
        )
    )

    model_cfg = yaml.safe_load(
        Path(cfg["references"]["model"]).read_text(
            encoding="utf-8"
        )
    )

    boundary = pd.Timestamp(cfg["data"]["holdout_start"])

    output = Path(cfg["artifacts"]["directory"]) / "development"
    output.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(
        model_cfg["training"]["cpu_threads"]
    )

    print("===== DEVELOPMENT DATA ONLY =====")

    raw = download_ohlcv(
        symbol=cfg["data"]["prediction_symbol"],
        start=cfg["data"]["development_start"],
        end=cfg["data"]["holdout_start"],
        interval=cfg["data"]["interval"],
    )

    assert raw.index.max() < boundary

    raw.to_csv(output / "development_ohlcv.csv")

    features = build_stationary_features(
        raw,
        volume_reference=model_cfg["features"]["volume_reference"],
    )

    targets = build_targets(
        raw,
        horizon=cfg["data"]["target_horizon"],
    )

    dataset = features.join(targets).dropna()

    assert dataset.index.max() < boundary
    assert dataset["label_end"].max() < boundary
    assert features.shape[1] == 69

    fit_idx, val_idx = holdout_split(
        dataset.index,
        dataset["label_end"],
        cfg["training"]["inner_validation_size"],
    )

    assert (
        dataset["label_end"].iloc[fit_idx].max()
        < dataset.index[val_idx[0]]
    )

    columns = features.columns.tolist()

    x = dataset[columns].to_numpy()
    y = dataset["target"].to_numpy()

    trainer_config = {
        **model_cfg["model"],
        **{
            k: v
            for k, v in model_cfg["training"].items()
            if k != "cpu_threads"
        },
        "input_size": len(columns),
        "seed": model_cfg["project"]["seed"],
    }

    print("===== CHRONOLOGICAL PARTITIONS =====")
    print("Raw data end:", raw.index.max())
    print("Fit start:", dataset.index[fit_idx[0]])
    print("Fit end:", dataset.index[fit_idx[-1]])
    print("Validation start:", dataset.index[val_idx[0]])
    print("Validation end:", dataset.index[val_idx[-1]])
    print("Last label end:", dataset["label_end"].max())
    print("Holdout boundary:", boundary)
    print("Fit observations:", len(fit_idx))
    print("Validation observations:", len(val_idx))

    print("===== FINAL DEVELOPMENT TRAINING =====")

    trainer = LSTMTrainer(**trainer_config)

    trainer.fit(
        x[fit_idx],
        y[fit_idx],
        x[val_idx],
        y[val_idx],
    )

    sequence_length = model_cfg["model"]["sequence_length"]
    baseline_idx = fit_idx[sequence_length - 1:]

    logistic = build_logistic_model()
    logistic.fit(x[baseline_idx], y[baseline_idx])

    metadata = {
        "build": "014",
        "experiment": "EXP007",
        "symbol": cfg["data"]["prediction_symbol"],
        "horizon": cfg["data"]["target_horizon"],
        "features": columns,
        "feature_method": "stationary",
        "feature_config": model_cfg["features"],
        "data_end": cfg["data"]["holdout_start"],
        "test_start": cfg["data"]["holdout_start"],
        "fit_start": str(dataset.index[fit_idx[0]]),
        "fit_end": str(dataset.index[fit_idx[-1]]),
        "validation_start": str(dataset.index[val_idx[0]]),
        "validation_end": str(dataset.index[val_idx[-1]]),
        "last_label_end": str(dataset["label_end"].max()),
        "fit_observations": len(fit_idx),
        "validation_observations": len(val_idx),
        "historical_probability": float(y[baseline_idx].mean()),
        "holdout_accessed": False,
        "holdout_evaluated": False,
        "seed": model_cfg["project"]["seed"],
        "trainer_config": trainer_config,
    }

    save_model(
        trainer,
        output / "model",
        metadata=metadata,
    )

    joblib.dump(logistic, output / "logistic.joblib")

    pd.DataFrame(trainer.history).to_csv(
        output / "training_history.csv",
        index=False,
    )

    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    files = sorted(
        p for p in output.rglob("*") if p.is_file()
    )

    with (output / "SHA256SUMS.txt").open(
        "w", encoding="utf-8", newline="\n"
    ) as manifest:
        for path in files:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            relative = path.relative_to(output).as_posix()
            manifest.write(f"{digest}  {relative}\n")

    print("===== DEVELOPMENT TRAINING SUMMARY =====")
    print("Features:", len(columns))
    print("Epochs completed:", len(trainer.history))
    print("Archived files:", len(files))
    print("Holdout downloaded: NO")
    print("Holdout evaluated: NO")
    print("STATUS: BUILD 014 B.2.1 TRAINING COMPLETED")


if __name__ == "__main__":
    main()
