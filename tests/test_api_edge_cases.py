"""BUILD 015 targeted API defensive-path tests."""

import sys
import ntpath

from pathlib import Path, PureWindowsPath

import pytest

from pydantic import ValidationError

from atr_quant_ml.api import integrity
from atr_quant_ml.api.integrity import ArchiveIntegrityError
from atr_quant_ml.api.repository import (
    parse_cell,
    ResourceFormatError,
)
from atr_quant_ml.api.schemas import (
    AnalyticsResponse,
    ChartCatalog,
    DatasetCatalog,
    DatasetResponse,
    IntegrityResponse,
)


# ==================================================
# ARCHIVE INTEGRITY
# ==================================================


@pytest.mark.parametrize(
    "name,expected",
    [
        ("CON", True),
        ("metrics.csv", False),
    ],
)
def test_windows_reserved_fallback(
    monkeypatch, name, expected
):
    monkeypatch.delattr(
        ntpath, "isreserved", raising=False
    )

    def legacy_checker(self):
        return self.name == "CON"

    monkeypatch.setattr(
        PureWindowsPath,
        "is_reserved",
        legacy_checker,
    )

    assert integrity.is_windows_reserved(name) is expected


def test_resolved_path_escape(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    root.mkdir()

    target = root / "metrics.csv"
    target.write_bytes(b"test")

    outside = tmp_path / "outside.csv"

    original = Path.resolve

    def fake_resolve(self, *args, **kwargs):
        if self == target:
            return outside
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", fake_resolve)

    with pytest.raises(
        ArchiveIntegrityError,
        match="Resource escapes archive root",
    ):
        integrity.safe_path(root, "metrics.csv")


def test_path_oserror(tmp_path, monkeypatch):
    def denied(path):
        raise PermissionError("Simulated access denied")

    monkeypatch.setattr(integrity, "reject_link", denied)

    with pytest.raises(
        ArchiveIntegrityError,
        match="Archive path unavailable",
    ):
        integrity.safe_path(tmp_path, "metrics.csv")


@pytest.mark.parametrize("kind", ["missing", "directory"])
def test_sha256_non_regular_file(tmp_path, kind):
    target = tmp_path / "resource"

    if kind == "directory":
        target.mkdir()

    with pytest.raises(
        ArchiveIntegrityError,
        match="Resource is not a regular file",
    ):
        integrity.sha256_file(target)


@pytest.mark.parametrize(
    "operation",
    ["sha256", "bounded"],
)
def test_resource_read_denied(
    tmp_path, monkeypatch, operation
):
    target = tmp_path / "metrics.csv"
    target.write_bytes(b"value\n1\n")

    original = Path.open

    def denied(self, *args, **kwargs):
        if self == target:
            raise PermissionError("Simulated read failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", denied)

    with pytest.raises(
        ArchiveIntegrityError,
        match="Resource cannot be read",
    ):
        if operation == "sha256":
            integrity.sha256_file(target)
        else:
            integrity.read_bounded(target, 1024)


def test_invalid_manifest_encoding(tmp_path):
    manifest = tmp_path / "SHA256SUMS.txt"
    manifest.write_bytes(b"\xff\xfe\xff")

    with pytest.raises(
        ArchiveIntegrityError,
        match="Invalid manifest encoding",
    ):
        integrity.load_manifest(tmp_path)


# ==================================================
# REPOSITORY NUMERIC VALIDATION
# ==================================================


def test_integer_conversion_limit():
    previous = sys.get_int_max_str_digits()

    try:
        sys.set_int_max_str_digits(640)

        with pytest.raises(
            ResourceFormatError,
            match="Invalid integer value",
        ):
            parse_cell("9" * 641)

    finally:
        sys.set_int_max_str_digits(previous)


# ==================================================
# PYDANTIC RESPONSE CONTRACTS
# ==================================================


def valid_dataset():
    return {
        "experiment_id": "EXP007",
        "dataset": "portfolio_metrics",
        "source": "evaluation/portfolio_metrics.csv",
        "sha256": "a" * 64,
        "columns": ["strategy", "sharpe"],
        "total": 1,
        "offset": 0,
        "limit": 100,
        "count": 1,
        "rows": [
            {
                "strategy": "A06_frozen",
                "sharpe": 0.972597,
            }
        ],
    }


def test_invalid_dataset_catalog_count():
    with pytest.raises(
        ValidationError,
        match="Invalid dataset count",
    ):
        DatasetCatalog(
            experiment_id="EXP007",
            count=1,
            datasets=[],
        )


def test_duplicate_dataset_columns():
    payload = valid_dataset()
    payload["columns"] = ["strategy", "strategy"]

    with pytest.raises(
        ValidationError,
        match="Duplicate column names",
    ):
        DatasetResponse(**payload)


def test_analytics_experiment_mismatch():
    data = DatasetResponse(**valid_dataset())

    with pytest.raises(
        ValidationError,
        match="Experiment ID mismatch",
    ):
        AnalyticsResponse(
            experiment_id="EXP006",
            available=True,
            data=data,
        )


@pytest.mark.parametrize(
    "reason",
    [None, ""],
)
def test_unavailable_analytics_without_reason(reason):
    with pytest.raises(
        ValidationError,
        match="Invalid unavailable response",
    ):
        AnalyticsResponse(
            experiment_id="EXP007",
            available=False,
            reason=reason,
        )


def test_unavailable_analytics_with_data():
    with pytest.raises(
        ValidationError,
        match="Invalid unavailable response",
    ):
        AnalyticsResponse(
            experiment_id="EXP007",
            available=False,
            reason="Unavailable",
            data=DatasetResponse(**valid_dataset()),
        )


def test_invalid_chart_catalog_count():
    with pytest.raises(
        ValidationError,
        match="Invalid chart count",
    ):
        ChartCatalog(
            experiment_id="EXP007",
            count=1,
            charts=[],
        )


def valid_integrity():
    return {
        "experiment_id": "EXP007",
        "expected_files": 1,
        "verified_files": 1,
        "missing_files": [],
        "mismatched_files": [],
        "uncovered_files": [],
        "checksums_valid": True,
        "coverage_complete": True,
    }


@pytest.mark.parametrize(
    "field",
    [
        "missing_files",
        "mismatched_files",
        "uncovered_files",
    ],
)
def test_duplicate_integrity_entries(field):
    payload = valid_integrity()
    payload[field] = ["metrics.csv", "metrics.csv"]

    with pytest.raises(
        ValidationError,
        match="Duplicate integrity entries",
    ):
        IntegrityResponse(**payload)


def test_overlapping_integrity_failures():
    payload = valid_integrity()
    payload["missing_files"] = ["metrics.csv"]
    payload["mismatched_files"] = ["metrics.csv"]

    with pytest.raises(
        ValidationError,
        match="Overlapping integrity failures",
    ):
        IntegrityResponse(**payload)


@pytest.mark.parametrize(
    "field,value,message",
    [
        (
            "expected_files",
            2,
            "Invalid integrity counts",
        ),
        (
            "checksums_valid",
            False,
            "Invalid checksum status",
        ),
        (
            "coverage_complete",
            False,
            "Invalid coverage status",
        ),
    ],
)
def test_inconsistent_integrity_response(
    field, value, message
):
    payload = valid_integrity()
    payload[field] = value

    with pytest.raises(
        ValidationError,
        match=message,
    ):
        IntegrityResponse(**payload)
