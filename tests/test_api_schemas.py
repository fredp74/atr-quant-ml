"""Validation tests for public API contracts."""

import json

import pytest

from pydantic import ValidationError

from atr_quant_ml.api.schemas import (
    AnalyticsResponse,
    ChartCatalog,
    ChartInfo,
    DatasetCatalog,
    DatasetInfo,
    DatasetResponse,
    ErrorResponse,
    ExperimentDetail,
    ExperimentList,
    ExperimentSummary,
    HealthResponse,
    IntegrityResponse,
    VersionResponse,
)


def make_page(**changes):
    values = {
        "experiment_id": "EXP007",
        "dataset": "primary_hypothesis_tests",
        "source": "evaluation/primary_hypothesis_tests.csv",
        "sha256": "a" * 64,
        "columns": ["strategy", "p_value", "reject_null"],
        "total": 1,
        "offset": 0,
        "limit": 100,
        "count": 1,
        "rows": [{
            "strategy": "A06_frozen",
            "p_value": None,
            "reject_null": False,
        }],
    }
    values.update(changes)
    return DatasetResponse(**values)


def make_experiment():
    return ExperimentSummary(
        experiment_id="EXP007",
        build="014",
        title="Final Holdout",
        archive="final_holdout",
        inference_scope="reserved_historical_holdout",
        prospective_validation=False,
        dataset_count=6,
        chart_count=12,
    )


def make_integrity(**changes):
    values = {
        "experiment_id": "EXP007",
        "expected_files": 39,
        "verified_files": 39,
        "missing_files": [],
        "mismatched_files": [],
        "uncovered_files": [],
        "checksums_valid": True,
        "coverage_complete": True,
    }
    values.update(changes)
    return IntegrityResponse(**values)


def test_health():
    assert HealthResponse().status == "ok"


def test_version():
    result = VersionResponse(
        package_version="0.1.0",
        build="015",
        organization="AlgoTradingResearch",
    )
    assert result.api_version == "v1"


def test_experiment_summary():
    assert make_experiment().dataset_count == 6


def test_experiment_detail():
    result = ExperimentDetail(
        **make_experiment().model_dump(),
        description="Reserved historical holdout",
        limitations=["Not prospective validation"],
        metadata={"primary_objective_achieved": False},
    )
    assert result.prospective_validation is False


def test_experiment_list():
    result = ExperimentList(
        count=1,
        experiments=[make_experiment()],
    )
    assert result.count == 1


def test_invalid_experiment_count():
    with pytest.raises(ValidationError):
        ExperimentList(count=2, experiments=[])


def test_dataset_info():
    result = DatasetInfo(
        name="metrics",
        source="metrics.csv",
        sha256="a" * 64,
        columns=["sharpe"],
        total=8,
    )
    assert result.total == 8


def test_dataset_catalog():
    result = DatasetCatalog(
        experiment_id="EXP007",
        count=0,
        datasets=[],
    )
    assert result.datasets == []


def test_dataset_page():
    assert make_page().count == 1


def test_json_null_preserved():
    data = json.loads(make_page().model_dump_json())
    assert data["rows"][0]["p_value"] is None


def test_json_boolean_preserved():
    data = json.loads(make_page().model_dump_json())
    assert data["rows"][0]["reject_null"] is False


def test_numeric_types_preserved():
    page = make_page(
        columns=["integer", "float", "boolean", "text"],
        rows=[{
            "integer": 7,
            "float": 0.123456789012345,
            "boolean": True,
            "text": "007",
        }],
    )

    row = json.loads(page.model_dump_json())["rows"][0]

    assert type(row["integer"]) is int
    assert type(row["float"]) is float
    assert type(row["boolean"]) is bool
    assert row["text"] == "007"
    assert row["float"] == 0.123456789012345


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_nonfinite_rejected(value):
    with pytest.raises(ValidationError):
        make_page(
            columns=["value"],
            rows=[{"value": value}],
        )


@pytest.mark.parametrize("limit", [0, -1, 1001])
def test_invalid_limit(limit):
    with pytest.raises(ValidationError):
        make_page(limit=limit)


def test_negative_offset():
    with pytest.raises(ValidationError):
        make_page(offset=-1)


def test_invalid_count():
    with pytest.raises(ValidationError):
        make_page(count=2)


def test_invalid_page_size():
    with pytest.raises(ValidationError):
        make_page(total=2)


def test_offset_beyond_total():
    page = make_page(offset=10, count=0, rows=[])
    assert page.count == 0


def test_invalid_row_schema():
    with pytest.raises(ValidationError):
        make_page(rows=[{"unexpected": 1}])


def test_invalid_sha256():
    with pytest.raises(ValidationError):
        make_page(sha256="invalid")


def test_available_analytics():
    result = AnalyticsResponse(
        experiment_id="EXP007",
        available=True,
        data=make_page(),
    )
    assert result.data is not None


def test_unavailable_analytics():
    result = AnalyticsResponse(
        experiment_id="EXP005",
        available=False,
        reason="No dedicated economic metrics table",
    )
    assert result.data is None


def test_invalid_analytics():
    with pytest.raises(ValidationError):
        AnalyticsResponse(
            experiment_id="EXP007",
            available=True,
        )


def test_chart_catalog():
    chart = ChartInfo(
        name="equity_curves",
        source="charts/equity_curves.png",
        sha256="b" * 64,
        size_bytes=1000,
        url="/api/v1/experiments/EXP007/charts/equity_curves",
    )

    catalog = ChartCatalog(
        experiment_id="EXP007",
        count=1,
        charts=[chart],
    )

    assert catalog.charts[0].media_type == "image/png"


def test_integrity_complete():
    result = make_integrity()
    assert result.checksums_valid is True
    assert result.coverage_complete is True


def test_legacy_integrity_exception():
    result = make_integrity(
        experiment_id="EXP003-ROBUSTNESS",
        expected_files=13,
        verified_files=13,
        uncovered_files=[".gitattributes"],
        coverage_complete=False,
    )

    assert result.checksums_valid is True
    assert result.coverage_complete is False


def test_corrupted_archive_status():
    result = make_integrity(
        verified_files=38,
        mismatched_files=["metrics.csv"],
        checksums_valid=False,
    )

    assert result.checksums_valid is False
    assert result.coverage_complete is True


def test_error_response():
    result = ErrorResponse(
        code="resource_not_found",
        message="Unknown research resource",
    )
    assert result.code == "resource_not_found"
