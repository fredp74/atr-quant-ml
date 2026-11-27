"""HTTP validation of archived economic metrics."""

import hashlib
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from atr_quant_ml.api.app import create_app
from atr_quant_ml.api.settings import APISettings


BASE = "/api/v1/experiments"

ARCHIVE_ROOT = Path("docs/research").resolve()

AVAILABLE = [
    (
        "EXP004",
        "performance_summary",
        "performance_summary.csv",
        9,
        18,
    ),
    (
        "EXP006",
        "portfolio_metrics",
        "economics/portfolio_metrics.csv",
        26,
        19,
    ),
    (
        "EXP007",
        "portfolio_metrics",
        "evaluation/portfolio_metrics.csv",
        8,
        18,
    ),
]

UNAVAILABLE = [
    "EXP003-ROBUSTNESS",
    "EXP005",
]


@pytest.fixture
def client():
    with TestClient(create_app()) as instance:
        yield instance


@pytest.mark.parametrize(
    "experiment_id,name,source,total,columns",
    AVAILABLE,
)
def test_available_metrics(
    client, experiment_id, name, source, total, columns
):
    response = client.get(
        f"{BASE}/{experiment_id}/metrics"
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/json"
    )

    payload = response.json()

    assert payload["experiment_id"] == experiment_id
    assert payload["available"] is True
    assert payload["reason"] is None

    data = payload["data"]

    assert data["experiment_id"] == experiment_id
    assert data["dataset"] == name
    assert data["source"] == source
    assert data["total"] == total
    assert data["count"] == total
    assert data["offset"] == 0
    assert data["limit"] == 100
    assert len(data["columns"]) == columns
    assert len(data["rows"]) == total


@pytest.mark.parametrize(
    "experiment_id",
    UNAVAILABLE,
)
def test_unavailable_metrics(client, experiment_id):

    response = client.get(
        f"{BASE}/{experiment_id}/metrics"
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["experiment_id"] == experiment_id
    assert payload["available"] is False
    assert payload["reason"]
    assert payload["data"] is None


@pytest.mark.parametrize(
    "experiment_id,name,source,total,columns",
    AVAILABLE,
)
@pytest.mark.parametrize(
    "offset,limit",
    [
        (0, 100),
        (0, 1),
        (2, 3),
        (7, 5),
        (100, 100),
        (0, 1000),
    ],
)
def test_metrics_dataset_parity(
    client,
    experiment_id,
    name,
    source,
    total,
    columns,
    offset,
    limit,
):
    params = {
        "offset": offset,
        "limit": limit,
    }

    metrics = client.get(
        f"{BASE}/{experiment_id}/metrics",
        params=params,
    )

    dataset = client.get(
        f"{BASE}/{experiment_id}/datasets/{name}",
        params=params,
    )

    assert metrics.status_code == 200
    assert dataset.status_code == 200

    payload = metrics.json()

    assert payload["available"] is True
    assert payload["data"] == dataset.json()

    assert payload["data"]["count"] == min(
        limit,
        max(0, total - offset),
    )


@pytest.mark.parametrize(
    "experiment_id",
    ["EXP007", "EXP005"],
)
@pytest.mark.parametrize(
    "params",
    [
        {"offset": -1},
        {"offset": "invalid"},
        {"offset": 1.5},
        {"offset": "true"},
        {"limit": 0},
        {"limit": -1},
        {"limit": 1001},
        {"limit": "invalid"},
    ],
)
def test_invalid_pagination(
    client, experiment_id, params
):
    response = client.get(
        f"{BASE}/{experiment_id}/metrics",
        params=params,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "experiment_id",
    ["UNKNOWN", "exp007", "EXP003"],
)
def test_unknown_experiment(client, experiment_id):

    response = client.get(
        f"{BASE}/{experiment_id}/metrics"
    )

    assert response.status_code == 404


def test_native_exp006_schema(client):

    data = client.get(
        f"{BASE}/EXP006/metrics"
    ).json()["data"]

    assert "role" in data["columns"]

    row = data["rows"][0]

    assert row["strategy"] == "A06_adaptive"
    assert row["role"] == "primary"
    assert type(row["initial_capital"]) is int
    assert type(row["observations"]) is int


def test_native_exp004_nulls(client):

    data = client.get(
        f"{BASE}/EXP004/metrics"
    ).json()["data"]

    assert sum(
        row["terminal_turnover"] is None
        for row in data["rows"]
    ) == 6

    assert sum(
        row["terminal_cost"] is None
        for row in data["rows"]
    ) == 6

    assert sum(
        row["final_position"] is None
        for row in data["rows"]
    ) == 6


def test_holdout_metrics(client):

    response = client.get(
        f"{BASE}/EXP007/metrics",
        params={"offset": 2, "limit": 1},
    )

    assert response.status_code == 200

    row = response.json()["data"]["rows"][0]

    assert row["strategy"] == "A06_frozen"
    assert row["initial_capital"] == 100000.0
    assert row["observations"] == 1146

    assert row["final_equity"] == pytest.approx(
        162130.77462518716
    )

    assert row["sharpe"] == pytest.approx(
        0.9725971091418854
    )

    assert row["max_drawdown"] == pytest.approx(
        -0.10478431452987114
    )


@pytest.mark.parametrize(
    "experiment_id,archive,source",
    [
        (
            "EXP004",
            "signal_optimization",
            "performance_summary.csv",
        ),
        (
            "EXP006",
            "portfolio_allocation",
            "economics/portfolio_metrics.csv",
        ),
        (
            "EXP007",
            "final_holdout",
            "evaluation/portfolio_metrics.csv",
        ),
    ],
)
def test_metrics_checksum(
    client, experiment_id, archive, source
):
    data = client.get(
        f"{BASE}/{experiment_id}/metrics"
    ).json()["data"]

    expected = hashlib.sha256(
        (ARCHIVE_ROOT / archive / source).read_bytes()
    ).hexdigest()

    assert data["sha256"] == expected


def test_missing_archive(tmp_path):

    settings = APISettings(
        archive_root=tmp_path
    )

    with TestClient(create_app(settings)) as client:

        response = client.get(
            f"{BASE}/EXP007/metrics"
        )

        assert response.status_code == 503
        assert str(tmp_path) not in response.text


def test_corrupted_metrics(tmp_path):

    target = tmp_path / "final_holdout"

    shutil.copytree(
        ARCHIVE_ROOT / "final_holdout",
        target,
    )

    resource = (
        target / "evaluation/portfolio_metrics.csv"
    )

    with resource.open("ab") as stream:
        stream.write(b"\nCORRUPTED\n")

    settings = APISettings(
        archive_root=tmp_path
    )

    with TestClient(create_app(settings)) as client:

        response = client.get(
            f"{BASE}/EXP007/metrics"
        )

        assert response.status_code == 503
        assert str(tmp_path) not in response.text


@pytest.mark.parametrize(
    "method",
    ["POST", "PUT", "PATCH", "DELETE"],
)
def test_read_only_metrics(client, method):

    response = client.request(
        method,
        f"{BASE}/EXP007/metrics",
    )

    assert response.status_code == 405


def test_openapi_metrics(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    route = response.json()["paths"][
        "/api/v1/experiments/{id}/metrics"
    ]

    assert set(route) == {"get"}

    operation = route["get"]

    assert "200" in operation["responses"]
    assert "404" in operation["responses"]
    assert "422" in operation["responses"]
    assert "503" in operation["responses"]

    parameters = {
        parameter["name"]: parameter
        for parameter in operation["parameters"]
    }

    assert parameters["offset"]["schema"]["minimum"] == 0
    assert parameters["limit"]["schema"]["minimum"] == 1
    assert parameters["limit"]["schema"]["maximum"] == 1000
