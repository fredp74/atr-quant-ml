"""Historical portfolio allocation research - EXP006."""

from pathlib import Path
import hashlib
import json
import tempfile
import time

import numpy as np
import pandas as pd
import yaml

from atr_quant_ml.backtesting.allocation import (
    dynamic_passive_allocation,
)
from atr_quant_ml.backtesting.portfolio_allocation import (
    run_portfolio_walk_forward,
    execution_settings,
)
from atr_quant_ml.regimes.classification import (
    build_causal_market_frame,
)
from atr_quant_ml.regimes.trend import (
    classify_trend_regime,
)
from atr_quant_ml.regimes.protocol import (
    verify_protocol_integrity,
    load_effective_protocol,
)

from analyze_regime_economics import source_snapshot
from analyze_regime_predictions import load_dataset


CONFIG = Path("configs/portfolio_allocation_exp006.yaml")
MANIFEST = Path("docs/protocols/EXP006_protocol.sha256")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_protocol():
    result = {}

    for line in MANIFEST.read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        path = Path(filename.lstrip("*"))

        assert sha256(path) == digest, path
        result[path.as_posix()] = digest

    assert len(result) == 5

    return result


def main():
    started = time.perf_counter()

    config = yaml.safe_load(
        CONFIG.read_text(encoding="utf-8")
    )

    protocol = verify_protocol()
    verify_protocol_integrity()

    previous, _ = load_effective_protocol()
    sources = source_snapshot(previous)

    assert len(sources) == 20

    settings = config["data"]
    path = Path(settings["reference"])

    assert sha256(path) == settings["expected_sha256"]

    dataset = pd.read_csv(
        path,
        parse_dates=["Date", "source_date"],
    ).set_index("Date")

    assert len(dataset) == 7332
    assert dataset.index.is_unique
    assert dataset.index.is_monotonic_increasing

    assert (
        dataset["source_date"] < dataset.index
    ).all()

    np.testing.assert_array_equal(
        dataset["source_date"].iloc[1:].to_numpy(),
        dataset.index[:-1].to_numpy(),
    )

    assert dataset.groupby("fold").size().tolist() == [
        508, 1706, 1706, 1706, 1706
    ]

    causal = build_causal_market_frame(
        dataset["asset_return"],
        information_lag=settings["information_lag"],
    )

    trend = classify_trend_regime(
        causal["market_index"],
        **previous["trend"],
    )

    dataset["trend_regime"] = trend["trend_regime"]

    # Independently compare the validation inputs
    # against the existing EXP005 reconstruction.
    reference = load_dataset(previous)

    validation = dataset.loc[
        dataset["fold"].isin(settings["validation_folds"])
    ]

    assert validation.index.equals(reference.index)
    assert len(validation) == 6824

    for column in ["asset_return", "probability"]:
        np.testing.assert_allclose(
            validation[column],
            reference[column],
            rtol=0,
            atol=1e-12,
        )

    assert np.array_equal(
        validation["trend_regime"].astype(str),
        reference["trend_regime"].astype(str),
    )

    print("Frozen source integrity: PASS")
    print("EXP005 input parity: PASS")
    print("Historical observations:", len(dataset))
    print("Validation observations:", len(validation))

    result = run_portfolio_walk_forward(
        dataset, config
    )

    assert len(result["calibration_scores"]) == 84

    assert result["selections"][
        "calibration_observations"
    ].tolist() == [506, 2212, 3918, 5624]

    candidates = result["candidate_allocations"]
    assert candidates.shape == (7332, 21)

    strategies = {
        "A06_adaptive": result["daily"],
    }

    metrics = [{
        "strategy": "A06_adaptive",
        "role": "primary",
        **result["metrics"],
    }]

    execution = execution_settings(config)

    def evaluate(name, weights, role):
        daily, summary = dynamic_passive_allocation(
            validation["asset_return"],
            weights,
            **execution,
        )

        strategies[name] = daily

        metrics.append({
            "strategy": name,
            "role": role,
            **summary,
        })

    for name in candidates.columns:
        evaluate(
            name,
            candidates.loc[validation.index, name],
            "descriptive_candidate",
        )

    for name, exposure in [
        ("passive_25", 0.25),
        ("passive_50", 0.50),
        ("passive_75", 0.75),
        ("buy_and_hold", 1.0),
    ]:
        evaluate(
            name,
            pd.Series(exposure, index=validation.index),
            "benchmark",
        )

    summary = pd.DataFrame(metrics)

    assert len(summary) == 26

    daily_parts = []

    for name, frame in strategies.items():
        assert frame.index.equals(validation.index)
        assert frame["position"].between(0, 1).all()
        assert np.isfinite(frame["net_return"]).all()

        part = frame.copy()
        part.insert(0, "strategy", name)
        part["fold"] = validation["fold"]
        part["trend_regime"] = validation["trend_regime"]

        daily_parts.append(part)

    daily = pd.concat(daily_parts)
    assert len(daily) == 26 * 6824

    assert source_snapshot(previous) == sources
    assert verify_protocol() == protocol

    output = Path(config["artifacts"]["directory"])
    assert not output.exists()

    output.parent.mkdir(parents=True, exist_ok=True)

    tables = {
        "daily_portfolios.csv": daily,
        "portfolio_metrics.csv": summary,
        "walk_forward_selections.csv": result["selections"],
        "calibration_scores.csv": result["calibration_scores"],
        "candidate_allocations.csv": candidates,
    }

    metadata = {
        "experiment": "EXP006",
        "build": "013",
        "observations": len(dataset),
        "validation_observations": len(validation),
        "candidates": 21,
        "calibration_evaluations": 84,
        "strategies": 26,
        "primary_strategy": "A06_adaptive",
        "inference_scope": "exploratory",
        "model_retraining": False,
        "final_holdout_used": False,
        "independent_confirmation": False,
        "formal_inference_executed": False,
        "source_sha256": {
            Path(k).as_posix(): v
            for k, v in sources.items()
        },
        "protocol_sha256": protocol,
        "elapsed_seconds": time.perf_counter() - started,
    }

    with tempfile.TemporaryDirectory(
        dir=output.parent
    ) as temporary:

        staging = Path(temporary) / "archive"
        staging.mkdir()

        for filename, table in tables.items():
            table.to_csv(
                staging / filename,
                index=filename in {
                    "daily_portfolios.csv",
                    "candidate_allocations.csv",
                },
                float_format="%.17g",
                lineterminator="\n",
            )

        (staging / "metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
            newline="\n",
        )

        hashes = {
            file.name: sha256(file)
            for file in sorted(staging.iterdir())
        }

        (staging / "SHA256SUMS.txt").write_text(
            "".join(
                f"{digest}  {name}\n"
                for name, digest in hashes.items()
            ),
            encoding="utf-8",
            newline="\n",
        )

        for name, digest in hashes.items():
            assert sha256(staging / name) == digest

        staging.rename(output)

    print("\n===== WALK-FORWARD SELECTIONS =====")
    print(result["selections"].to_string(index=False))

    print("\n===== ECONOMIC PERFORMANCE =====")

    columns = [
        "strategy",
        "role",
        "cagr",
        "annual_volatility",
        "sharpe",
        "max_drawdown",
        "market_exposure",
        "turnover",
        "final_equity",
    ]

    print(
        summary[columns].round(6).to_string(index=False)
    )

    print("\n===== EXP006 VALIDATION =====")
    print("Candidate universe: 21")
    print("Calibration evaluations: 84")
    print("Portfolio strategies: 26")
    print("Validation observations: 6824")
    print("Daily portfolio rows:", len(daily))
    print("Frozen source integrity: PASS")
    print("Protocol integrity: PASS")
    print("Archive integrity: PASS")
    print("Final holdout used: NO")
    print("Formal statistical inference: NOT EXECUTED")
    print("Elapsed seconds:", round(
        time.perf_counter() - started, 3
    ))
    print("STATUS: BUILD 013 D HISTORICAL EVALUATION PASSED")


if __name__ == "__main__":
    main()
