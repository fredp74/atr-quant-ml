"""Regression tests for EXP005 source snapshot normalization."""

import sys
from pathlib import Path

import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "scripts"),
)

from audit_regime_robustness import (
    normalize_source_snapshot,
)


DIGEST = "a" * 64


def test_windows_path_normalization():

    windows = {
        r"artifacts\EXP004\returns.csv": DIGEST,
    }

    portable = {
        "artifacts/EXP004/returns.csv": DIGEST,
    }

    assert (
        normalize_source_snapshot(windows)
        == normalize_source_snapshot(portable)
    )


def test_path_object_normalization():

    snapshot = {
        Path("artifacts/returns.csv"): DIGEST,
    }

    assert normalize_source_snapshot(snapshot) == {
        "artifacts/returns.csv": DIGEST,
    }


def test_changed_digest_detected():

    original = {
        "returns.csv": DIGEST,
    }

    changed = {
        "returns.csv": "b" * 64,
    }

    assert (
        normalize_source_snapshot(original)
        != normalize_source_snapshot(changed)
    )


def test_missing_source_detected():

    original = {
        "returns.csv": DIGEST,
        "positions.csv": DIGEST,
    }

    incomplete = {
        "returns.csv": DIGEST,
    }

    assert (
        normalize_source_snapshot(original)
        != normalize_source_snapshot(incomplete)
    )


def test_duplicate_normalized_source():

    snapshot = {
        r"artifacts\returns.csv": DIGEST,
        "artifacts/returns.csv": DIGEST,
    }

    with pytest.raises(ValueError, match="Duplicate"):

        normalize_source_snapshot(snapshot)


@pytest.mark.parametrize("digest", [
    "",
    "a" * 63,
    "a" * 65,
    "z" * 64,
    None,
    123,
])
def test_invalid_digest(digest):

    with pytest.raises(ValueError, match="SHA256"):

        normalize_source_snapshot({
            "returns.csv": digest,
        })


def test_invalid_snapshot():

    with pytest.raises(TypeError):

        normalize_source_snapshot([])


def test_empty_source_key():

    with pytest.raises(ValueError, match="Empty"):

        normalize_source_snapshot({
            "": DIGEST,
        })


def test_input_not_modified():

    snapshot = {
        r"artifacts\returns.csv": DIGEST,
    }

    original = snapshot.copy()

    normalize_source_snapshot(snapshot)

    assert snapshot == original
