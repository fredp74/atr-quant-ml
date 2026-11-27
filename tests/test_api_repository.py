"""Tests for the read-only research archive repository."""

import hashlib
import json

from pathlib import Path, PurePosixPath

import pytest

from atr_quant_ml.api.registry import list_experiments

from atr_quant_ml.api.repository import (
    ArchiveRepository,
    ResourceFormatError,
    parse_cell,
    parse_csv,
    parse_metadata,
    validate_pagination,
    PNG_SIGNATURE,
)


ROOT = Path(__file__).resolve().parents[1] / "docs/research"

EXPERIMENTS = list_experiments()

DATASETS = [
    (e.experiment_id, PurePosixPath(path).stem)
    for e in EXPERIMENTS
    for path in e.datasets
]

CHARTS = [
    (e.experiment_id, PurePosixPath(path).stem)
    for e in EXPERIMENTS
    for path in e.charts
]


@pytest.fixture
def repository():
    return ArchiveRepository(ROOT)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("", None),
        ("True", True),
        ("False", False),
        ("true", True),
        ("false", False),
        ("42", 42),
        ("-42", -42),
        ("0", 0),
        ("0.972597", 0.972597),
        ("-0.104784", -0.104784),
        ("1e-5", 0.00001),
        ("2022-05-02", "2022-05-02"),
        ("A06_frozen", "A06_frozen"),
        ("001", "001"),
        ("EXP007", "EXP007"),
    ],
)
def test_parse_cell(value, expected):
    result = parse_cell(value)

    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    "value",
    ["NaN", "inf", "-inf", "Infinity", "1e999"],
)
def test_nonfinite_cell(value):
    with pytest.raises(ResourceFormatError):
        parse_cell(value)


@pytest.mark.parametrize(
    "offset, limit",
    [
        (-1, 100),
        (0, 0),
        (0, 1001),
        (True, 100),
        (0, True),
        (1.5, 100),
        (0, 1.5),
    ],
)
def test_invalid_pagination(offset, limit):
    with pytest.raises(ValueError):
        validate_pagination(offset, limit)


def test_default_pagination():
    data = b"x\n" + b"1\n" * 150

    result = parse_csv(data)

    assert result["total_rows"] == 150
    assert result["returned_rows"] == 100
    assert result["limit"] == 100


def test_pagination_offset():
    data = b"x\n1\n2\n3\n4\n"

    result = parse_csv(data, offset=1, limit=2)

    assert result["rows"] == [{"x": 2}, {"x": 3}]
    assert result["total_rows"] == 4


def test_pagination_beyond_end():
    result = parse_csv(b"x\n1\n", offset=100)

    assert result["rows"] == []
    assert result["total_rows"] == 1


def test_csv_native_types():
    result = parse_csv(
        b"name,value,significant,p_value\n"
        b"A06,0.97,False,\n"
    )

    assert result["rows"] == [{
        "name": "A06",
        "value": 0.97,
        "significant": False,
        "p_value": None,
    }]


def test_csv_quoted_text():
    result = parse_csv(b'name\n"alpha,beta"\n')

    assert result["rows"] == [
        {"name": "alpha,beta"}
    ]


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"a,a\n1,2\n",
        b"a,\n1,2\n",
        b"a,b\n1\n",
        b"a\n1,2\n",
        b'a\n"unterminated',
        b"\xff",
    ],
)
def test_invalid_csv(data):
    with pytest.raises(ResourceFormatError):
        parse_csv(data)


def test_valid_metadata():
    data = b'{"value": null, "validated": false}'

    assert parse_metadata(data) == {
        "value": None,
        "validated": False,
    }


@pytest.mark.parametrize(
    "data",
    [
        b"[]",
        b"invalid",
        b'{"value": NaN}',
        b'{"value": Infinity}',
        b'{"value": 1e999}',
        b'{"value": 1, "value": 2}',
    ],
)
def test_invalid_metadata(data):
    with pytest.raises(ResourceFormatError):
        parse_metadata(data)


def test_experiment_count(repository):
    assert len(repository.experiments()) == 5


@pytest.mark.parametrize(
    "experiment_id, name",
    DATASETS,
)
def test_real_dataset(repository, experiment_id, name):
    result = repository.dataset(
        experiment_id, name, limit=10
    )

    assert result["experiment_id"] == experiment_id
    assert result["name"] == name
    assert result["columns"]
    assert result["total_rows"] > 0
    assert result["returned_rows"] == min(
        10, result["total_rows"]
    )

    assert len(result["sha256"]) == 64

    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "experiment_id, name",
    CHARTS,
)
def test_real_chart(repository, experiment_id, name):
    data, sha256 = repository.chart(
        experiment_id, name
    )

    assert data.startswith(PNG_SIGNATURE)
    assert hashlib.sha256(data).hexdigest() == sha256


@pytest.mark.parametrize(
    "experiment",
    EXPERIMENTS,
    ids=lambda e: e.experiment_id,
)
def test_real_metadata(repository, experiment):
    result = repository.metadata(
        experiment.experiment_id
    )

    assert set(result) == set(experiment.metadata)

    for value in result.values():
        assert len(value["sha256"]) == 64
        assert isinstance(value["data"], dict)

    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "experiment",
    EXPERIMENTS,
    ids=lambda e: e.experiment_id,
)
def test_metrics(repository, experiment):
    result = repository.metrics(
        experiment.experiment_id
    )

    if experiment.metrics is None:
        assert result is None
    else:
        assert result["source"] == experiment.metrics


@pytest.mark.parametrize(
    "experiment",
    EXPERIMENTS,
    ids=lambda e: e.experiment_id,
)
def test_statistics(repository, experiment):
    result = repository.statistics(
        experiment.experiment_id
    )

    assert result["source"] == experiment.statistics


def test_holdout_portfolio_metrics(repository):
    result = repository.metrics("EXP007")

    assert result["total_rows"] == 8

    strategy = next(
        row for row in result["rows"]
        if row["strategy"] == "A06_frozen"
    )

    assert strategy["sharpe"] == pytest.approx(
        0.972597, abs=1e-6
    )

    assert strategy["cagr"] == pytest.approx(
        0.112112, abs=1e-6
    )


def test_holdout_hypotheses(repository):
    result = repository.statistics("EXP007")

    assert result["total_rows"] == 7

    assert sum(
        row["reject_null"]
        for row in result["rows"]
    ) == 1


def test_regime_null_preservation(repository):
    result = repository.statistics(
        "EXP005", limit=1000
    )

    assert result["total_rows"] == 528

    assert sum(
        row["p_value_holm"] is None
        for row in result["rows"]
    ) == 113


def test_unknown_experiment(repository):
    with pytest.raises(KeyError):
        repository.datasets("EXP999")


def test_unknown_dataset(repository):
    with pytest.raises(KeyError):
        repository.dataset("EXP007", "../secret")


def test_unknown_chart(repository):
    with pytest.raises(KeyError):
        repository.chart("EXP007", "../secret")


def test_repository_integrity(repository):
    result = repository.integrity("EXP007")

    assert result.checksums_valid
    assert result.verified_files == 39
