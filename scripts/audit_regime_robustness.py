"""Audit the frozen EXP005 statistical research archive.

ATR Quant ML - BUILD 012 J.7.
AlgoTradingResearch.
"""

import hashlib
import json

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_regime_economics import (
    source_snapshot,
)

from atr_quant_ml.regimes.protocol import (
    load_effective_protocol,
    verify_protocol_integrity,
)


ROOT = Path(
    "artifacts/market_regimes/EXP005/"
    "statistical_robustness"
)

KEYS = [
    "dimension",
    "regime",
    "strategy",
    "benchmark",
    "metric",
]

CONFIG_KEYS = [
    "method",
    "block_size",
    *KEYS,
]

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


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def normalize_source_snapshot(snapshot):
    """Normalize source keys without weakening SHA256 checks."""

    if not isinstance(snapshot, dict):
        raise TypeError("Expected source snapshot dictionary")

    normalized = {}

    for key, digest in snapshot.items():

        name = str(key).replace("\\", "/")

        if not name:
            raise ValueError("Empty source key")

        if name in normalized:
            raise ValueError(
                f"Duplicate normalized source: {name}"
            )

        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(
                char not in "0123456789abcdef"
                for char in digest
            )
        ):
            raise ValueError(
                f"Invalid SHA256 digest: {name}"
            )

        normalized[name] = digest

    return normalized


def verify_archive():

    expected = {
        *EXPECTED_ROWS,
        "metadata.json",
    }

    actual = {
        path.name
        for path in ROOT.iterdir()
    }

    assert actual == {
        *expected,
        "SHA256SUMS",
    }

    verified = set()

    for line in (
        ROOT / "SHA256SUMS"
    ).read_text(
        encoding="utf-8"
    ).splitlines():

        digest, filename = line.split(
            "  ", 1
        )

        assert filename in expected
        assert filename not in verified

        assert sha256(
            ROOT / filename
        ) == digest

        verified.add(filename)

    assert verified == expected

    print("Archive files verified:", len(verified))

    return verified


def independent_holm(values):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    assert values.ndim == 1
    assert np.isfinite(values).all()
    assert ((values >= 0) & (values <= 1)).all()

    order = np.argsort(
        values,
        kind="stable",
    )

    result = np.empty_like(values)

    running_maximum = 0.0

    for rank, index in enumerate(order):

        candidate = (
            len(values) - rank
        ) * values[index]

        running_maximum = max(
            running_maximum,
            candidate,
        )

        result[index] = min(
            1.0,
            running_maximum,
        )

    return result


def main():

    print("===== EXP005 GLOBAL STATISTICAL AUDIT =====")

    config, runtime_settings = (
        load_effective_protocol()
    )

    settings = config[
        "statistical_robustness"
    ]

    protocol = {
        Path(path).as_posix(): sha256(path)
        for path in verify_protocol_integrity()
    }

    assert len(protocol) == 4

    sources = source_snapshot(config)

    assert len(sources) == 20

    verify_archive()

    metadata = json.loads(
        (ROOT / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    assert metadata["protocol_sha256"] == protocol
    archived_sources = normalize_source_snapshot(
        metadata["source_sha256"]
    )

    current_sources = normalize_source_snapshot(
        sources
    )

    assert len(archived_sources) == 20
    assert len(current_sources) == 20

    assert archived_sources == current_sources, (
        "Historical source snapshot mismatch"
    )

    print("Source snapshot normalization: PASS")

    assert (
        metadata["statistical_settings"]
        == settings
    )

    assert (
        metadata["runtime_settings"]
        == runtime_settings
    )

    assert settings["replications"] == 50000

    print("Protocol integrity: PASS")
    print("Historical source integrity: PASS")
    print("Effective configuration: PASS")

    tables = {}

    for filename, expected in EXPECTED_ROWS.items():

        frame = pd.read_csv(ROOT / filename)

        assert len(frame) == expected

        tables[filename] = frame

        print(
            f"{filename}: "
            f"{len(frame)} rows PASS"
        )

    universe = tables[
        "hypothesis_universe.csv"
    ]

    raw = tables[
        "bootstrap_inference.csv"
    ]

    tests = tables[
        "hypothesis_tests.csv"
    ]

    primary = tables[
        "primary_hypothesis_tests.csv"
    ]

    summary = tables[
        "configuration_summary.csv"
    ]

    stability = tables[
        "leave_one_fold_out.csv"
    ]

    contributions = tables[
        "fold_contributions.csv"
    ]

    runtime = tables[
        "runtime_summary.csv"
    ]

    assert not universe.duplicated(KEYS).any()
    assert not raw.duplicated(CONFIG_KEYS).any()
    assert not tests.duplicated(CONFIG_KEYS).any()

    expected_universe = set(
        universe[KEYS].itertuples(
            index=False,
            name=None,
        )
    )

    assert len(expected_universe) == 528

    expected_configs = set(product(
        settings["methods"],
        settings["block_sizes"],
    ))

    actual_configs = set(
        tests[
            ["method", "block_size"]
        ].itertuples(
            index=False,
            name=None,
        )
    )

    assert actual_configs == expected_configs

    pd.testing.assert_frame_equal(
        raw.sort_values(CONFIG_KEYS)
        .reset_index(drop=True),
        tests[raw.columns]
        .sort_values(CONFIG_KEYS)
        .reset_index(drop=True),
    )

    print("Raw inference consistency: PASS")
    print("Hypothesis uniqueness: PASS")

    total_rejected = 0
    total_testable = 0
    total_untestable = 0

    for (method, block), group in tests.groupby(
        ["method", "block_size"],
        sort=False,
    ):

        assert len(group) == 528

        actual_universe = set(
            group[KEYS].itertuples(
                index=False,
                name=None,
            )
        )

        assert actual_universe == expected_universe

        testable = group[
            "testable"
        ].to_numpy(dtype=bool)

        p_values = group[
            "p_value"
        ].to_numpy(dtype=float)

        adjusted = group[
            "p_value_holm"
        ].to_numpy(dtype=float)

        assert (
            group["replications"] == 50000
        ).all()

        assert (
            group["valid_replications"]
            + group["invalid_replications"]
            == 50000
        ).all()

        assert (
            group.loc[
                testable,
                "invalid_replications",
            ] == 0
        ).all()

        assert np.isfinite(
            p_values[testable]
        ).all()

        assert np.isnan(
            p_values[~testable]
        ).all()

        assert np.isnan(
            adjusted[~testable]
        ).all()

        assert group.loc[
            ~testable,
            "reject_null",
        ].isna().all()

        holm_input = np.where(
            testable,
            p_values,
            1.0,
        )

        np.testing.assert_allclose(
            group["holm_input_p_value"],
            holm_input,
            rtol=0,
            atol=1e-14,
        )

        expected_adjusted = independent_holm(
            holm_input
        )

        np.testing.assert_allclose(
            adjusted[testable],
            expected_adjusted[testable],
            rtol=1e-12,
            atol=1e-12,
        )

        expected_rejection = (
            expected_adjusted[testable]
            <= settings["significance_level"]
        )

        np.testing.assert_array_equal(
            group.loc[
                testable,
                "reject_null",
            ].to_numpy(dtype=bool),
            expected_rejection,
        )

        observed = group[
            "observed"
        ].to_numpy(dtype=float)

        expected_conclusions = np.full(
            len(group),
            "not_testable",
            dtype=object,
        )

        expected_conclusions[testable] = (
            "inconclusive"
        )

        rejected = (
            testable
            & (
                expected_adjusted
                <= settings["significance_level"]
            )
        )

        assert not (
            rejected & (observed == 0)
        ).any()

        expected_conclusions[
            rejected & (observed > 0)
        ] = "outperformance"

        expected_conclusions[
            rejected & (observed < 0)
        ] = "underperformance"

        np.testing.assert_array_equal(
            group["conclusion"].to_numpy(),
            expected_conclusions,
        )

        counts = group[
            "conclusion"
        ].value_counts()

        record = summary.loc[
            (summary["method"] == method)
            & (summary["block_size"] == block)
        ]

        assert len(record) == 1

        record = record.iloc[0]

        assert record["hypotheses"] == 528
        assert record["testable"] == testable.sum()

        for conclusion in [
            "inconclusive",
            "not_testable",
            "outperformance",
            "underperformance",
        ]:

            assert record[conclusion] == counts.get(
                conclusion,
                0,
            )

        assert record["rejected"] == rejected.sum()

        total_rejected += int(rejected.sum())
        total_testable += int(testable.sum())
        total_untestable += int((~testable).sum())

        print(
            f"Holm audit: {method}/{block} PASS"
        )

    expected_primary = (
        (tests["method"] == settings["primary_method"])
        & (
            tests["block_size"]
            == settings["primary_block_size"]
        )
    )

    np.testing.assert_array_equal(
        tests["primary_configuration"],
        expected_primary,
    )

    pd.testing.assert_frame_equal(
        tests.loc[
            expected_primary
        ].reset_index(drop=True),
        primary.reset_index(drop=True),
    )

    assert total_testable == 2461
    assert total_untestable == 707
    assert total_rejected == 0

    assert primary["conclusion"].value_counts().to_dict() == {
        "inconclusive": 415,
        "not_testable": 113,
    }

    assert primary.loc[
        primary["testable"],
        "p_value_holm",
    ].eq(1.0).all()

    assert runtime["replications"].sum() == 300000

    assert metadata["bootstrap_trajectories"] == 300000
    assert metadata["statistical_evaluations"] == 3168
    assert metadata["primary_hypotheses"] == 528
    assert metadata["observations"] == 6824

    assert metadata[
        "formal_historical_inference_executed"
    ] is True

    assert not stability[
        "formal_inference"
    ].any()

    assert not stability.duplicated().any()
    assert not contributions.duplicated().any()

    assert len(stability) == 2112
    assert len(contributions) == 792

    for flag in [
        "model_retraining",
        "strategy_recalculation",
        "portfolio_optimization",
        "new_market_download",
        "final_holdout_used",
        "independent_confirmation",
    ]:

        assert metadata[flag] is False

    assert metadata["inference_scope"] == "exploratory"

    findings = Path(
        "docs/research_notes/"
        "EXP005_statistical_findings.md"
    )

    assert findings.is_file()
    assert findings.stat().st_size > 0

    assert source_snapshot(config) == sources

    assert {
        Path(path).as_posix(): sha256(path)
        for path in verify_protocol_integrity()
    } == protocol

    verify_archive()

    print("\n===== FINAL RESEARCH ACCOUNTING =====")

    print("Historical observations: 6824")
    print("Frozen historical sources: 20")
    print("Verified protocol files: 4")
    print("Bootstrap trajectories: 300000")
    print("Statistical evaluations: 3168")
    print("Testable evaluations:", total_testable)
    print("Non-testable evaluations:", total_untestable)
    print("Rejected hypotheses:", total_rejected)
    print("Primary hypotheses: 528")
    print("Stability evaluations: 2112")
    print("Fold contributions: 792")

    print("\n===== GLOBAL VALIDATION =====")

    print("Archive integrity: PASS")
    print("Protocol integrity: PASS")
    print("Source integrity: PASS")
    print("Hypothesis universe: PASS")
    print("Independent Holm verification: PASS")
    print("Scientific accounting: PASS")
    print("Temporal stability accounting: PASS")
    print("Scientific documentation presence: PASS")

    print("Historical bootstrap repeated: NO")
    print("Final holdout accessed: NO")
    print("Independent confirmation: NO")

    print(
        "STATUS: BUILD 012 J.7 GLOBAL STATISTICAL AUDIT PASSED"
    )


if __name__ == "__main__":

    main()
