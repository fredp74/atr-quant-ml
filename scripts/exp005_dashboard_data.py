"""Frozen dashboard inputs for EXP005.

ATR Quant ML - BUILD 012 K.1.
AlgoTradingResearch.
"""

import hashlib
import json

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from prepare_regime_robustness import (
    ResearchInputs,
    prepare_research_inputs,
)

from analyze_regime_economics import (
    source_snapshot,
)

from audit_regime_robustness import (
    normalize_source_snapshot,
)

from atr_quant_ml.regimes.protocol import (
    load_effective_protocol,
    verify_protocol_integrity,
)


CONFIG = Path(
    "configs/market_regimes_dashboard_exp005.yaml"
)

EXPECTED_ROWS = {
    "hypothesis_universe.csv": 528,
    "bootstrap_inference.csv": 3168,
    "hypothesis_tests.csv": 3168,
    "primary_hypothesis_tests.csv": 528,
    "configuration_summary.csv": 6,
    "leave_one_fold_out.csv": 2112,
    "fold_contributions.csv": 792,
    "runtime_summary.csv": 6,
}


@dataclass
class DashboardInputs:

    configuration: dict
    research: ResearchInputs
    statistical_tables: dict
    metadata: dict
    source_hashes: dict
    protocol_hashes: dict
    statistical_hashes: dict
    dashboard_config_hash: str


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:

        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def load_dashboard_config():

    with CONFIG.open(
        encoding="utf-8"
    ) as stream:

        config = yaml.safe_load(stream)

    assert config["project"]["experiment"] == "EXP005"
    assert config["project"]["build"] == "012"

    assert config["rendering"]["backend"] == "Agg"
    assert config["rendering"]["dpi"] == 300
    assert config["rendering"]["format"] == "png"

    assert config["artifacts"]["expected_charts"] == 24
    assert config["artifacts"]["overwrite"] is False

    for flag in [
        "independent_confirmation",
        "final_holdout_used",
        "model_retraining",
        "strategy_recalculation",
        "portfolio_optimization",
        "bootstrap_reexecution",
    ]:

        assert config["research"][flag] is False

    assert (
        config["research"]["inference_scope"]
        == "exploratory"
    )

    return config


def protocol_snapshot():

    return {
        Path(path).as_posix(): sha256(path)
        for path in verify_protocol_integrity()
    }


def statistical_snapshot(root):

    root = Path(root)

    expected = {
        *EXPECTED_ROWS,
        "metadata.json",
    }

    assert {
        path.name for path in root.iterdir()
    } == {
        *expected,
        "SHA256SUMS",
    }

    verified = {}

    for line in (
        root / "SHA256SUMS"
    ).read_text(
        encoding="utf-8"
    ).splitlines():

        digest, filename = line.split("  ", 1)

        assert filename in expected
        assert filename not in verified

        actual = sha256(root / filename)

        assert actual == digest

        verified[filename] = actual

    assert set(verified) == expected

    return verified


def verify_dashboard_inputs(data):

    config, _ = load_effective_protocol()

    current_sources = normalize_source_snapshot(
        source_snapshot(config)
    )

    assert current_sources == data.source_hashes

    assert (
        protocol_snapshot()
        == data.protocol_hashes
    )

    root = Path(
        data.configuration["artifacts"][
            "statistical_directory"
        ]
    )

    assert (
        statistical_snapshot(root)
        == data.statistical_hashes
    )

    assert (
        sha256(CONFIG)
        == data.dashboard_config_hash
    )


def load_dashboard_inputs():

    config_hash = sha256(CONFIG)

    configuration = load_dashboard_config()

    expected = configuration["inputs"]

    effective_config, _ = load_effective_protocol()

    source_hashes = normalize_source_snapshot(
        source_snapshot(effective_config)
    )

    protocol_hashes = protocol_snapshot()

    root = Path(
        configuration["artifacts"][
            "statistical_directory"
        ]
    )

    statistical_hashes = statistical_snapshot(root)

    assert len(source_hashes) == expected[
        "expected_historical_sources"
    ]

    assert len(protocol_hashes) == expected[
        "expected_protocol_files"
    ]

    assert len(statistical_hashes) == expected[
        "expected_statistical_files"
    ]

    research = prepare_research_inputs()

    assert len(research.market) == expected[
        "expected_observations"
    ]

    assert len(research.strategy_names) == expected[
        "expected_strategies"
    ]

    assert len(research.regime_labels) == expected[
        "expected_eligible_regimes"
    ]

    assert research.market.index.is_unique

    assert (
        research.market.index.is_monotonic_increasing
    )

    tables = {}

    for filename, rows in EXPECTED_ROWS.items():

        table = pd.read_csv(root / filename)

        assert len(table) == rows

        tables[Path(filename).stem] = table

    metadata = json.loads(
        (root / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    assert normalize_source_snapshot(
        metadata["source_sha256"]
    ) == source_hashes

    assert (
        metadata["protocol_sha256"]
        == protocol_hashes
    )

    assert metadata["observations"] == 6824
    assert metadata["bootstrap_trajectories"] == 300000
    assert metadata["statistical_evaluations"] == 3168
    assert metadata["primary_hypotheses"] == 528

    assert metadata["final_holdout_used"] is False
    assert metadata["independent_confirmation"] is False

    primary = tables["primary_hypothesis_tests"]

    assert set(primary["method"]) == {"stationary"}
    assert set(primary["block_size"]) == {63}

    assert primary[
        "conclusion"
    ].value_counts().to_dict() == {
        "inconclusive": 415,
        "not_testable": 113,
    }

    data = DashboardInputs(
        configuration=configuration,
        research=research,
        statistical_tables=tables,
        metadata=metadata,
        source_hashes=source_hashes,
        protocol_hashes=protocol_hashes,
        statistical_hashes=statistical_hashes,
        dashboard_config_hash=config_hash,
    )

    verify_dashboard_inputs(data)

    return data
