"""ATR Quant ML research experiment."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

from atr_quant_ml.data import download_ohlcv
from atr_quant_ml.data.targets import build_targets
from atr_quant_ml.features import (
    build_features,
    build_stationary_features,
)
from atr_quant_ml.models.logistic import build_logistic_model
from atr_quant_ml.models.persistence import save_model
from atr_quant_ml.training import LSTMTrainer
from atr_quant_ml.validation import (
    holdout_split,
    purged_walk_forward,
)
from atr_quant_ml.validation.metrics import (
    classification_metrics,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/lstm_cpu.yaml",
    )

    parser.add_argument(
        "--final-test",
        action="store_true",
        help="Evaluate the reserved holdout",
    )

    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    torch.set_num_threads(
        cfg["training"]["cpu_threads"]
    )

    seed = cfg["project"]["seed"]

    output = Path(cfg["artifacts"]["directory"])
    output.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("ALGOTRADINGRESEARCH - ATR QUANT ML")
    print("LSTM Quantitative Research Engine")
    print("=" * 65)

    raw = download_ohlcv(**cfg["data"])

    feature_cfg = cfg.get("features", {})
    feature_method = feature_cfg.get("method", "stanford")

    if feature_method == "stanford":
        features = build_features(raw)

    elif feature_method == "stationary":
        features = build_stationary_features(
            raw,
            volume_reference=feature_cfg.get(
                "volume_reference", 400
            ),
        )

    else:
        raise ValueError(
            f"Unknown feature method: {feature_method}"
        )

    print("Feature method:", feature_method)

    targets = build_targets(
        raw,
        horizon=cfg["target"]["horizon"],
    )

    dataset = features.join(targets).dropna()

    columns = features.columns.tolist()

    x = dataset[columns].to_numpy()
    y = dataset["target"].to_numpy()

    index = dataset.index
    label_end = dataset["label_end"]

    dev_idx, test_idx = holdout_split(
        index,
        label_end,
        cfg["validation"]["test_size"],
    )

    sequence_length = cfg["model"]["sequence_length"]

    trainer_config = {
        **cfg["model"],
        **{
            k: v
            for k, v in cfg["training"].items()
            if k != "cpu_threads"
        },
        "input_size": len(columns),
        "seed": seed,
    }

    print("Observations :", len(dataset))
    print("Features     :", len(columns))
    print("Development  :", len(dev_idx))
    print("Final test   :", len(test_idx))
    print("Test start   :", index[test_idx[0]])
    print("Device       :", trainer_config["device"])

    def evaluate(train_idx, eval_idx, name):

        inner_train, inner_val = holdout_split(
            index[train_idx],
            label_end,
            cfg["validation"]["inner_validation_size"],
        )

        fit_idx = train_idx[inner_train]
        val_idx = train_idx[inner_val]

        print("\n" + "=" * 65)
        print(name)
        print("Fit start  :", index[fit_idx[0]])
        print("Fit end    :", index[fit_idx[-1]])
        print("Validation :", index[val_idx[0]])
        print("Evaluation :", index[eval_idx[0]])
        print("=" * 65)

        trainer = LSTMTrainer(**trainer_config)

        trainer.fit(
            x[fit_idx],
            y[fit_idx],
            x[val_idx],
            y[val_idx],
        )

        # Supply only past feature context.
        context_start = eval_idx[0] - sequence_length + 1

        if context_start < 0:
            raise ValueError("Insufficient sequence context")

        context_idx = np.arange(
            context_start,
            eval_idx[-1] + 1,
        )

        if not np.array_equal(
            context_idx[sequence_length - 1:],
            eval_idx,
        ):
            raise ValueError("Evaluation indices not contiguous")

        p_lstm = trainer.predict_proba(x[context_idx])

        # Align the benchmark training endpoints with LSTM.
        baseline_idx = fit_idx[sequence_length - 1:]

        logistic = build_logistic_model()

        logistic.fit(
            x[baseline_idx],
            y[baseline_idx],
        )

        p_logistic = logistic.predict_proba(
            x[eval_idx]
        )[:, 1]

        historical_p = float(y[baseline_idx].mean())

        probabilities = {
            "majority": np.full(
                len(eval_idx),
                float(historical_p >= 0.5),
            ),
            "historical": np.full(
                len(eval_idx),
                historical_p,
            ),
            "logistic": p_logistic,
            "lstm": p_lstm,
        }

        scores = {
            model: classification_metrics(
                y[eval_idx], p
            )
            for model, p in probabilities.items()
        }

        print("\nMODEL PERFORMANCE")

        print(
            pd.DataFrame(scores).T.round(4).to_string()
        )

        predictions = pd.DataFrame(
            probabilities,
            index=index[eval_idx],
        )

        predictions["target"] = y[eval_idx]

        predictions["forward_return"] = (
            dataset["forward_return"].iloc[eval_idx].to_numpy()
        )

        predictions.to_csv(
            output / f"{name}_predictions.csv"
        )

        pd.DataFrame(trainer.history).to_csv(
            output / f"{name}_history.csv",
            index=False,
        )

        return scores, trainer, logistic

    if not args.final_test:

        results = []

        folds = purged_walk_forward(
            index[dev_idx],
            label_end,
            cfg["validation"]["n_splits"],
        )

        for number, (tr, va) in enumerate(folds, 1):

            scores, _, _ = evaluate(
                dev_idx[tr],
                dev_idx[va],
                f"fold_{number}",
            )

            for model, metrics in scores.items():
                results.append({
                    "fold": number,
                    "model": model,
                    **metrics,
                })

        results = pd.DataFrame(results)

        results.to_csv(
            output / "walk_forward_metrics.csv",
            index=False,
        )

        summary = (
            results.groupby("model")
            .mean(numeric_only=True)
            .drop(columns=["fold"])
        )

        print("\nWALK-FORWARD SUMMARY")
        print(summary.round(4).to_string())

        summary.to_csv(
            output / "walk_forward_summary.csv"
        )

        print("\nFinal holdout remains unevaluated.")

    else:

        scores, trainer, logistic = evaluate(
            dev_idx,
            test_idx,
            "final_test",
        )

        save_model(
            trainer,
            output / "model",
            metadata={
                "symbol": cfg["data"]["symbol"],
                "horizon": cfg["target"]["horizon"],
                "features": columns,
                "feature_method": feature_method,
                "feature_config": feature_cfg,
                "data_end": cfg["data"]["end"],
                "test_start": str(index[test_idx[0]]),
            },
        )

        joblib.dump(
            logistic,
            output / "logistic.joblib",
        )

        (output / "final_test_metrics.json").write_text(
            json.dumps(scores, indent=2),
            encoding="utf-8",
        )

    print("\nArtifacts:", output.resolve())
    print("STATUS: RESEARCH EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
