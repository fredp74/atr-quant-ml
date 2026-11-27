"""ATR Quant ML - BUILD 014 - EXP007.

Development-only portfolio selection.
AlgoTradingResearch.com
"""

import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml

from atr_quant_ml.backtesting.portfolio_allocation import (
    select_allocation,
)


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

    allocation_cfg = yaml.safe_load(
        Path(cfg["references"]["allocation"]).read_text(
            encoding="utf-8"
        )
    )

    root = Path(cfg["artifacts"]["directory"])

    subprocess.run(
        ["sha256sum", "-c", "SHA256SUMS.txt"],
        cwd=root / "development",
        check=True,
    )

    source = Path(cfg["references"]["development_dataset"])

    digest = hashlib.sha256(source.read_bytes()).hexdigest()

    if digest != cfg["references"]["development_sha256"]:
        raise ValueError("Development dataset checksum mismatch")

    historical = Path(
        allocation_cfg["artifacts"]["directory"]
    )

    subprocess.run(
        ["sha256sum", "-c", "SHA256SUMS.txt"],
        cwd=historical,
        check=True,
    )

    dataset = pd.read_csv(
        source, index_col="Date", parse_dates=True
    )

    candidates = pd.read_csv(
        historical / "candidate_allocations.csv",
        index_col=0,
        parse_dates=True,
    )

    boundary = pd.Timestamp(cfg["data"]["holdout_start"])

    assert len(dataset) == 7332
    assert dataset.index.is_unique
    assert dataset.index.is_monotonic_increasing
    assert dataset.index.max() < boundary
    assert dataset.index.equals(candidates.index)
    assert candidates.shape == (7332, 21)

    gap = allocation_cfg["data"]["calibration_return_gap"]

    calibration = dataset.iloc[:-gap]
    weights = candidates.iloc[:-gap]

    selected, scores = select_allocation(
        calibration["asset_return"],
        weights,
        allocation_cfg,
    )

    fallback = selected is None

    if fallback:
        exposure = allocation_cfg["selection"][
            "fallback_allocation"
        ]
    else:
        exposure = float(
            scores.loc[
                scores["candidate_id"].eq(selected),
                "market_exposure",
            ].iloc[0]
        )

    metadata = {
        "build": "014",
        "experiment": "EXP007",
        "strategy": "A06_frozen",
        "selected_candidate_id": selected,
        "fallback": fallback,
        "calibration_start": str(calibration.index.min()),
        "calibration_end": str(calibration.index.max()),
        "calibration_observations": len(calibration),
        "excluded_returns": gap,
        "candidate_count": len(scores),
        "eligible_count": int(scores["eligible"].sum()),
        "development_matched_exposure": exposure,
        "development_dataset_sha256": digest,
        "candidate_allocations_sha256": hashlib.sha256(
            (historical / "candidate_allocations.csv").read_bytes()
        ).hexdigest(),
        "holdout_accessed": False,
        "holdout_reselection_allowed": False,
    }

    output = root / "strategy"
    output.mkdir(parents=True, exist_ok=False)

    scores.to_csv(
        output / "calibration_scores.csv",
        index=False,
    )

    (output / "frozen_strategy.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    with (output / "SHA256SUMS.txt").open(
        "w", encoding="utf-8", newline="\n"
    ) as manifest:
        for path in sorted(output.iterdir()):
            if path.name == "SHA256SUMS.txt":
                continue

            checksum = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            manifest.write(f"{checksum}  {path.name}\n")

    print("===== FINAL STRATEGY SELECTION =====")
    print(json.dumps(metadata, indent=2))

    print("Holdout downloaded: NO")
    print("Holdout evaluated: NO")
    print("STATUS: EXP007 STRATEGY FROZEN")


if __name__ == "__main__":
    main()
