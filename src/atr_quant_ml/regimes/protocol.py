"""Frozen EXP005 statistical protocol and amendment loader."""

from pathlib import Path
import copy
import hashlib

import yaml


BASE_CONFIG = Path(
    "configs/market_regimes_exp005.yaml"
)

BASE_PROTOCOL = Path(
    "docs/protocols/EXP005_statistical_protocol.md"
)

BASE_MANIFEST = Path(
    "docs/protocols/EXP005_protocol.sha256"
)

AMENDMENT_CONFIG = Path(
    "configs/market_regimes_exp005_amendment_001.yaml"
)

AMENDMENT_PROTOCOL = Path(
    "docs/protocols/EXP005_statistical_amendment_001.md"
)

AMENDMENT_MANIFEST = Path(
    "docs/protocols/EXP005_amendment_001.sha256"
)


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def verify_manifest(manifest, expected_paths):

    verified = set()

    for line in Path(manifest).read_text(
        encoding="utf-8"
    ).splitlines():

        digest, filename = line.split(maxsplit=1)

        # Support GNU SHA256 text and binary manifest formats.
        filename = filename.strip()

        if filename.startswith("*"):
            filename = filename[1:]

        path = Path(filename)

        if path in verified:
            raise ValueError("Duplicate manifest entry")

        if path not in expected_paths:
            raise ValueError(
                f"Unexpected manifest entry: {path}"
            )

        if sha256(path) != digest:
            raise ValueError(
                f"SHA256 mismatch: {path}"
            )

        verified.add(path)

    if verified != set(expected_paths):
        raise ValueError("Incomplete manifest")

    return verified


def verify_protocol_integrity():

    base = verify_manifest(
        BASE_MANIFEST,
        {BASE_CONFIG, BASE_PROTOCOL},
    )

    amendment = verify_manifest(
        AMENDMENT_MANIFEST,
        {AMENDMENT_CONFIG, AMENDMENT_PROTOCOL},
    )

    return base | amendment


def load_effective_protocol():

    verify_protocol_integrity()

    original = yaml.safe_load(
        BASE_CONFIG.read_text(encoding="utf-8")
    )

    amendment = yaml.safe_load(
        AMENDMENT_CONFIG.read_text(encoding="utf-8")
    )

    if amendment["amendment_id"] != "EXP005-AMENDMENT-001":
        raise ValueError("Unexpected amendment")

    if amendment["base_configuration_sha256"] != sha256(
        BASE_CONFIG
    ):
        raise ValueError("Base configuration mismatch")

    if amendment["base_protocol_sha256"] != sha256(
        BASE_PROTOCOL
    ):
        raise ValueError("Base protocol mismatch")

    config = copy.deepcopy(original)

    settings = config["statistical_robustness"]

    overrides = amendment["statistical_overrides"]

    if set(overrides) != {
        "replications",
        "expected_bootstrap_trajectories",
    }:
        raise ValueError("Unauthorized protocol override")

    if settings["replications"] != amendment[
        "previous_replications"
    ]:
        raise ValueError("Original replication mismatch")

    settings.update(overrides)

    configurations = (
        len(settings["methods"])
        * len(settings["block_sizes"])
    )

    hypotheses = (
        settings["expected_eligible_regimes"]
        * len(settings["benchmarks"])
        * len(settings["metrics"])
    )

    if hypotheses != 528:
        raise ValueError("Hypothesis family mismatch")

    if settings["replications"] != 50000:
        raise ValueError("Unexpected replication count")

    if (
        configurations * settings["replications"]
        != settings["expected_bootstrap_trajectories"]
    ):
        raise ValueError("Trajectory count mismatch")

    if (
        hypotheses * configurations
        != settings["expected_total_evaluations"]
    ):
        raise ValueError("Evaluation count mismatch")

    minimum_holm = hypotheses / (
        settings["replications"] + 1
    )

    if minimum_holm > settings["significance_level"]:
        raise ValueError("Insufficient p-value resolution")

    runtime = copy.deepcopy(
        amendment["runtime"]
    )

    if runtime != {
        "blas_threads": 8,
        "sequential_configurations": True,
    }:
        raise ValueError("Unexpected runtime settings")

    return config, runtime
