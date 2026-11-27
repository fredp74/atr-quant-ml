"""HTTP tests for archived research experiments."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from atr_quant_ml.api.app import create_app
from atr_quant_ml.api.registry import EXPERIMENTS
from atr_quant_ml.api.repository import ArchiveRepository
from atr_quant_ml.api.settings import APISettings


BASE = "/api/v1/experiments"

IDS = [
    experiment.experiment_id
    for experiment in EXPERIMENTS
]

DATASETS = [
    (experiment.experiment_id, Path(source).stem)
    for experiment in EXPERIMENTS
    for source in experiment.datasets
]


@pytest.fixture(scope="module")
def client():

    with TestClient(create_app()) as instance:
        yield instance


@pytest.fixture(scope="module")
def repository():

    return ArchiveRepository(
        Path("docs/research").resolve()
    )


def test_experiment_catalog(client):

    response = client.get(BASE)

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 5

    assert [
        item["experiment_id"]
        for item in data["experiments"]
    ] == IDS

    assert sum(
        item["dataset_count"]
        for item in data["experiments"]
    ) == 33

    assert sum(
        item["chart_count"]
        for item in data["experiments"]
    ) == 67


@pytest.mark.parametrize("experiment_id", IDS)
def test_experiment_detail(client, experiment_id):

    response = client.get(
        f"{BASE}/{experiment_id}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["experiment_id"] == experiment_id
    assert data["prospective_validation"] is False
    assert data["description"]
    assert data["limitations"]
    assert data["metadata"]


def test_holdout_scientific_scope(client):

    data = client.get(
        f"{BASE}/EXP007"
    ).json()

    assert data["inference_scope"] == (
        "reserved_historical_holdout"
    )

    assert data["prospective_validation"] is False

    assert (
        "Primary scientific objective was not achieved."
        in data["limitations"]
    )

    assert (
        "Incremental LSTM value was not established."
        in data["limitations"]
    )


@pytest.mark.parametrize("experiment_id", IDS)
def test_dataset_catalog(
    client,
    repository,
    experiment_id,
):

    response = client.get(
        f"{BASE}/{experiment_id}/datasets"
    )

    assert response.status_code == 200

    data = response.json()

    expected = repository.datasets(experiment_id)

    assert data["count"] == len(expected)

    assert [
        item["name"]
        for item in data["datasets"]
    ] == list(expected)

    for item in data["datasets"]:

        record = repository.dataset(
            experiment_id,
            item["name"],
            limit=1,
        )

        assert item["sha256"] == record["sha256"]
        assert item["total"] == record["total_rows"]
        assert item["columns"] == record["columns"]


@pytest.mark.parametrize(
    "experiment_id,name",
    DATASETS,
)
def test_dataset_http_parity(
    client,
    repository,
    experiment_id,
    name,
):

    response = client.get(
        f"{BASE}/{experiment_id}/datasets/{name}",
        params={"offset": 0, "limit": 2},
    )

    assert response.status_code == 200

    data = response.json()

    expected = repository.dataset(
        experiment_id,
        name,
        offset=0,
        limit=2,
    )

    assert set(data) == {
        "experiment_id",
        "dataset",
        "source",
        "sha256",
        "columns",
        "total",
        "offset",
        "limit",
        "count",
        "rows",
    }

    assert data["experiment_id"] == experiment_id
    assert data["dataset"] == name
    assert data["source"] == expected["source"]
    assert data["sha256"] == expected["sha256"]
    assert data["columns"] == expected["columns"]
    assert data["total"] == expected["total_rows"]
    assert data["count"] == expected["returned_rows"]
    assert data["rows"] == expected["rows"]

    for actual, original in zip(
        data["rows"],
        expected["rows"],
        strict=True,
    ):
        assert list(actual) == list(original)

        for column in actual:
            assert type(actual[column]) is type(
                original[column]
            )


def test_default_pagination(client):

    data = client.get(
        f"{BASE}/EXP007/datasets/paired_net_returns"
    ).json()

    assert data["offset"] == 0
    assert data["limit"] == 100
    assert data["count"] == 100
    assert data["total"] == 1146


def test_offset_pagination(client):

    data = client.get(
        f"{BASE}/EXP007/datasets/portfolio_metrics",
        params={"offset": 2, "limit": 1},
    ).json()

    assert data["count"] == 1
    assert data["rows"][0]["strategy"] == "A06_frozen"


def test_maximum_pagination(client):

    data = client.get(
        f"{BASE}/EXP007/datasets/paired_net_returns",
        params={"limit": 1000},
    ).json()

    assert data["count"] == 1000


def test_last_page(client):

    data = client.get(
        f"{BASE}/EXP007/datasets/paired_net_returns",
        params={"offset": 1145, "limit": 100},
    ).json()

    assert data["count"] == 1


def test_empty_page(client):

    data = client.get(
        f"{BASE}/EXP007/datasets/portfolio_metrics",
        params={"offset": 100},
    ).json()

    assert data["count"] == 0
    assert data["rows"] == []
    assert data["total"] == 8


@pytest.mark.parametrize(
    "params",
    [
        {"offset": -1},
        {"offset": "abc"},
        {"offset": 1.5},
        {"limit": 0},
        {"limit": -1},
        {"limit": 1001},
        {"limit": "abc"},
        {"limit": 1.5},
    ],
)
def test_invalid_pagination(client, params):

    response = client.get(
        f"{BASE}/EXP007/datasets/portfolio_metrics",
        params=params,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "path",
    [
        "/UNKNOWN",
        "/exp007",
        "/UNKNOWN/datasets",
        "/UNKNOWN/integrity",
        "/UNKNOWN/datasets/portfolio_metrics",
        "/EXP007/datasets/unknown",
        "/EXP007/datasets/portfolio_metrics.csv",
    ],
)
def test_unknown_resources(client, path):

    response = client.get(BASE + path)

    assert response.status_code == 404

    assert response.json() == {
        "code": "resource_not_found",
        "message": (
            "Unknown experiment or research resource."
        ),
    }


@pytest.mark.parametrize(
    "experiment_id,expected",
    [
        ("EXP003-ROBUSTNESS", 13),
        ("EXP004", 27),
        ("EXP005", 41),
        ("EXP006", 36),
        ("EXP007", 39),
    ],
)
def test_archive_integrity(
    client,
    experiment_id,
    expected,
):

    response = client.get(
        f"{BASE}/{experiment_id}/integrity"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["expected_files"] == expected
    assert data["verified_files"] == expected
    assert data["checksums_valid"] is True

    if experiment_id == "EXP003-ROBUSTNESS":

        assert data["coverage_complete"] is False
        assert data["uncovered_files"] == [
            ".gitattributes"
        ]

    else:

        assert data["coverage_complete"] is True
        assert data["uncovered_files"] == []


def test_native_boolean_preservation(client):

    data = client.get(
        f"{BASE}/EXP007/datasets/"
        "primary_hypothesis_tests"
    ).json()

    assert data["count"] == 7

    assert data["rows"][0]["reject_null"] is True
    assert data["rows"][1]["reject_null"] is False


def test_native_null_preservation(client):

    data = client.get(
        f"{BASE}/EXP005/datasets/"
        "primary_hypothesis_tests",
        params={"limit": 1000},
    ).json()

    assert data["count"] == 528

    assert sum(
        row["p_value_holm"] is None
        for row in data["rows"]
    ) == 113


def test_missing_archive(client, tmp_path):

    app = create_app(
        APISettings(
            archive_root=tmp_path / "missing"
        )
    )

    with TestClient(app) as isolated:

        response = isolated.get(
            f"{BASE}/EXP007/datasets/portfolio_metrics"
        )

    assert response.status_code == 503
    assert response.json()["code"] == (
        "archive_unavailable"
    )

    assert str(tmp_path) not in response.text


@pytest.mark.parametrize(
    "method",
    ["POST", "PUT", "PATCH", "DELETE"],
)
def test_read_only_methods(client, method):

    response = client.request(
        method,
        f"{BASE}/EXP007",
    )

    assert response.status_code == 405


def test_openapi_experiment_routes(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    expected = {
        BASE,
        BASE + "/{id}",
        BASE + "/{id}/datasets",
        BASE + "/{id}/datasets/{name}",
        BASE + "/{id}/integrity",
    }

    assert expected.issubset(paths)

    for path in expected:
        assert set(paths[path]) == {"get"}
