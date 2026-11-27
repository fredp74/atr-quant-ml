"""ATR Quant ML - Research Experiment Comparison."""

from pathlib import Path
import re

import pandas as pd


def main():
    root = Path(__file__).resolve().parents[1]
    artifacts = root / "artifacts"

    files = sorted(
        artifacts.glob("*/walk_forward_summary.csv")
    )

    frames = []

    for file in files:
        frame = pd.read_csv(file)

        folder = file.parent.name

        match = re.search(
            r"_exp(\d+)$", folder
        )

        experiment = (
            "EXP001"
            if folder == "lstm_sp500"
            else f"EXP{match.group(1)}"
            if match
            else folder
        )

        frame.insert(0, "experiment", experiment)
        frames.append(frame)

    if not frames:
        raise RuntimeError("No experiment results found")

    results = pd.concat(frames, ignore_index=True)

    columns = [
        "experiment",
        "model",
        "accuracy",
        "balanced_accuracy",
        "roc_auc",
        "brier_score",
        "log_loss",
    ]

    results = results[columns]

    print("=" * 80)
    print("ALGOTRADINGRESEARCH - ATR QUANT ML")
    print("RESEARCH EXPERIMENT COMPARISON ENGINE")
    print("=" * 80)

    print(results.round(4).to_string(index=False))

    print("\nLSTM PERFORMANCE COMPARISON")

    lstm = results.loc[results["model"] == "lstm"]

    print(lstm.round(4).to_string(index=False))

    output = artifacts / "comparison"
    output.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output / "experiment_comparison.csv",
        index=False,
    )

    print("\nExperiments found:", len(files))
    print("Artifacts:", output.resolve())
    print("STATUS: COMPARISON COMPLETED")


if __name__ == "__main__":
    main()
