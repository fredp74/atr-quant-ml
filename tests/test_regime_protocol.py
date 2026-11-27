"""Regression tests for frozen EXP005 protocol integrity."""

import hashlib
from pathlib import Path

import pytest

from atr_quant_ml.regimes.protocol import (
    verify_manifest,
    verify_protocol_integrity,
    load_effective_protocol,
)


@pytest.fixture
def files(tmp_path):

    first = tmp_path / "config.yaml"
    second = tmp_path / "protocol.md"

    first.write_bytes(b"replications: 50000\n")
    second.write_bytes(b"# Scientific protocol\n")

    return first, second


def digest(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


@pytest.mark.parametrize("marker", [" ", "*"])
def test_manifest_formats(
    tmp_path,
    files,
    marker,
):

    manifest = tmp_path / "manifest.sha256"

    manifest.write_text(
        "".join(
            f"{digest(path)} {marker}{path}\n"
            for path in files
        ),
        encoding="utf-8",
    )

    assert verify_manifest(
        manifest,
        set(files),
    ) == set(files)


def test_modified_file(tmp_path, files):

    manifest = tmp_path / "manifest.sha256"

    manifest.write_text(
        "".join(
            f"{digest(path)}  {path}\n"
            for path in files
        ),
        encoding="utf-8",
    )

    files[0].write_bytes(
        b"replications: 10000\n"
    )

    with pytest.raises(ValueError):
        verify_manifest(manifest, set(files))


def test_incomplete_manifest(tmp_path, files):

    manifest = tmp_path / "manifest.sha256"

    manifest.write_text(
        f"{digest(files[0])}  {files[0]}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        verify_manifest(manifest, set(files))


def test_duplicate_manifest_entry(tmp_path, files):

    manifest = tmp_path / "manifest.sha256"

    manifest.write_text(
        (
            f"{digest(files[0])}  {files[0]}\n"
        ) * 2,
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        verify_manifest(manifest, {files[0]})


def test_unexpected_manifest_entry(tmp_path, files):

    manifest = tmp_path / "manifest.sha256"

    manifest.write_text(
        f"{digest(files[1])}  {files[1]}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        verify_manifest(manifest, {files[0]})


def test_real_protocol_integrity():

    assert len(
        verify_protocol_integrity()
    ) == 4


def test_effective_protocol():

    config, runtime = load_effective_protocol()

    settings = config["statistical_robustness"]

    assert settings["replications"] == 50000
    assert settings["expected_bootstrap_trajectories"] == 300000
    assert settings["expected_primary_hypotheses"] == 528
    assert settings["expected_total_evaluations"] == 3168

    assert settings["primary_method"] == "stationary"
    assert settings["primary_block_size"] == 63

    assert settings["seed"] == 42
    assert settings["ddof"] == 0
    assert settings["risk_free_rate"] == 0

    assert runtime["blas_threads"] == 8
    assert runtime["sequential_configurations"]

    assert not settings["final_holdout_used"]
    assert not settings["model_retraining"]
    assert not settings["portfolio_optimization"]

    assert settings["inference_scope"] == "exploratory"


def test_effective_protocol_independent_copies():

    first, runtime = load_effective_protocol()

    first["statistical_robustness"]["replications"] = 1

    runtime["blas_threads"] = 1

    second, second_runtime = load_effective_protocol()

    assert second["statistical_robustness"]["replications"] == 50000
    assert second_runtime["blas_threads"] == 8


def test_original_protocol_preserved():

    import yaml

    original = yaml.safe_load(
        Path(
            "configs/market_regimes_exp005.yaml"
        ).read_text(encoding="utf-8")
    )

    settings = original["statistical_robustness"]

    assert settings["replications"] == 10000
    assert settings["expected_bootstrap_trajectories"] == 60000
