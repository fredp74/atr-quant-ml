"""HTTP tests for archived statistical inference results."""

import hashlib
import shutil
from collections import Counter
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from atr_quant_ml.api.app import create_app
from atr_quant_ml.api.settings import APISettings


ROOT = Path("docs/research").resolve()

BASE = "/api/v1/experiments"

CASES = [
    (
        "EXP003-ROBUSTNESS",
        "statistical_robustness",
        "hypothesis_tests.csv",
        162,
        21,
    ),
    (
        "EXP004",
        "signal_optimization",
        "hypothesis_tests.csv",
        144,
        19,
    ),
    (
        "EXP005",
        "market_regimes",
        "statistics/primary_hypothesis_tests.csv",
        528,
        37,
    ),
    (
        "EXP006",
        "portfolio_allocation",
        "statistics/primary_hypothesis_tests.csv",
        27,
        22,
    ),
    (
        "EXP007",
        "final_holdout",
        "evaluation/primary_hypothesis_tests.csv",
        7,
        18,
    ),
]


@pytest.fixture(scope="module")
def client():

    settings = APISettings(archive_root=ROOT)

    with TestClient(create_app(settings)) as test_client:
        yield test_client


def statistics_url(experiment_id):

    return f"{BASE}/{experiment_id}/statistics"


def read_statistics(client, experiment_id):

    response = client.get(
        statistics_url(experiment_id),
        params={"limit": 1000},
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["available"] is True
    assert payload["reason"] is None

    return payload["data"]


@pytest.mark.parametrize(
    "experiment_id,archive,source,total,columns",
    CASES,
)
def test_available_statistics(
    client,
    experiment_id,
    archive,
    source,
    total,
    columns,
):

    data = read_statistics(client, experiment_id)

    assert data["experiment_id"] == experiment_id
    assert data["dataset"] == Path(source).stem
    assert data["source"] == source
    assert data["total"] == total
    assert data["count"] == total
    assert len(data["rows"]) == total
    assert len(data["columns"]) == columns

    for row in data["rows"]:
        assert list(row) == data["columns"]


@pytest.mark.parametrize(
    "experiment_id,archive,source,total,columns",
    CASES,
)
@pytest.mark.parametrize(
    "offset,limit",
    [
        (0, 100),
        (0, 1),
        (2, 3),
        (7, 5),
        (100, 100),
        (1000, 100),
        (0, 1000),
    ],
)
def test_statistics_dataset_parity(
    client,
    experiment_id,
    archive,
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

    statistics = client.get(
        statistics_url(experiment_id),
        params=params,
    )

    dataset = client.get(
        f"{BASE}/{experiment_id}/datasets/{Path(source).stem}",
        params=params,
    )

    assert statistics.status_code == 200
    assert dataset.status_code == 200

    payload = statistics.json()
    data = payload["data"]

    assert payload["available"] is True
    assert payload["reason"] is None
    assert data == dataset.json()
    assert data["offset"] == offset
    assert data["limit"] == limit

    expected = min(limit, max(0, total - offset))

    assert data["count"] == expected
    assert len(data["rows"]) == expected


@pytest.mark.parametrize(
    "experiment_id,archive,source,total,columns",
    CASES,
)
def test_statistics_default_pagination(
    client,
    experiment_id,
    archive,
    source,
    total,
    columns,
):

    response = client.get(
        statistics_url(experiment_id)
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["offset"] == 0
    assert data["limit"] == 100
    assert data["count"] == min(100, total)


@pytest.mark.parametrize(
    "params",
    [
        {"offset": -1},
        {"offset": "invalid"},
        {"offset": 1.5},
        {"limit": 0},
        {"limit": -1},
        {"limit": 1001},
        {"limit": "invalid"},
        {"limit": 1.5},
    ],
)
@pytest.mark.parametrize(
    "experiment_id",
    ["EXP005", "EXP007"],
)
def test_invalid_pagination(
    client,
    experiment_id,
    params,
):

    response = client.get(
        statistics_url(experiment_id),
        params=params,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "experiment_id",
    ["UNKNOWN", "exp007", "EXP003"],
)
def test_unknown_experiment(client, experiment_id):

    response = client.get(
        statistics_url(experiment_id)
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "experiment_id,archive,source,total,columns",
    CASES,
)
def test_statistics_checksum(
    client,
    experiment_id,
    archive,
    source,
    total,
    columns,
):

    data = read_statistics(client, experiment_id)

    path = ROOT / archive / source

    expected = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    assert data["sha256"] == expected


def test_exp003_native_statistics(client):

    data = read_statistics(
        client,
        "EXP003-ROBUSTNESS",
    )

    assert "p_adjusted" in data["columns"]
    assert "significant" in data["columns"]
    assert "p_value_holm" not in data["columns"]

    for row in data["rows"]:

        assert row["significant"] is False
        assert row["conclusion"] == "inconclusive"
        assert 0 <= row["p_adjusted"] <= 1


def test_exp004_native_statistics(client):

    data = read_statistics(client, "EXP004")

    assert "p_value_holm" in data["columns"]
    assert "reject_null" not in data["columns"]

    for row in data["rows"]:

        assert row["p_value_holm"] == 1.0
        assert row["conclusion"] == "inconclusive"


def test_exp005_nullable_statistics(client):

    data = read_statistics(client, "EXP005")

    rows = data["rows"]

    testable = [
        row for row in rows
        if row["testable"] is True
    ]

    not_testable = [
        row for row in rows
        if row["testable"] is False
    ]

    assert len(testable) == 415
    assert len(not_testable) == 113

    for row in testable:

        assert row["p_value_holm"] == 1
        assert row["reject_null"] is False
        assert row["conclusion"] == "inconclusive"
        assert type(row["ci_excludes_zero"]) is bool

    for row in not_testable:

        assert row["p_value"] is None
        assert row["p_value_holm"] is None
        assert row["reject_null"] is None
        assert row["ci_lower"] is None
        assert row["ci_upper"] is None
        assert row["ci_excludes_zero"] is None
        assert row["conclusion"] == "not_testable"


def test_exp006_statistical_decisions(client):

    data = read_statistics(client, "EXP006")

    rows = data["rows"]

    assert all(
        row["testable"] is True
        for row in rows
    )

    assert Counter(
        row["reject_null"] for row in rows
    ) == {False: 25, True: 2}

    assert Counter(
        row["conclusion"] for row in rows
    ) == {
        "inconclusive": 25,
        "outperformance": 2,
    }


def test_exp007_primary_hypotheses(client):

    data = read_statistics(client, "EXP007")

    rows = data["rows"]

    assert len(rows) == 7

    assert all(
        row["metric"] == "sharpe_delta"
        for row in rows
    )

    assert all(
        row["strategy"] == "A06_frozen"
        for row in rows
    )

    assert all(
        row["testable"] is True
        for row in rows
    )

    rejected = [
        row for row in rows
        if row["reject_null"] is True
    ]

    assert len(rejected) == 1

    result = rejected[0]

    assert result["benchmark"] == "exp003_baseline"
    assert result["superiority"] is True
    assert result["underperformance"] is False

    assert result["observed"] == pytest.approx(
        0.9657636684628582
    )

    assert result["p_holm"] == pytest.approx(
        0.022119557608847824
    )

    assert result["ci_lower"] == pytest.approx(
        0.2961632782623515
    )

    assert result["ci_upper"] == pytest.approx(
        1.571012442891287
    )


def test_exp007_buy_and_hold(client):

    data = read_statistics(client, "EXP007")

    row = next(
        row for row in data["rows"]
        if row["benchmark"] == "buy_and_hold"
    )

    assert row["reject_null"] is False
    assert row["superiority"] is False
    assert row["underperformance"] is False
    assert row["p_holm"] == 1.0

    assert row["ci_lower"] < 0 < row["ci_upper"]


def test_missing_archive(tmp_path):

    settings = APISettings(archive_root=tmp_path)

    with TestClient(create_app(settings)) as client:

        response = client.get(
            statistics_url("EXP007")
        )

    assert response.status_code == 503
    assert response.json()["code"] == "archive_unavailable"
    assert str(tmp_path) not in response.text


def test_corrupted_statistics(tmp_path):

    source = ROOT / "final_holdout"
    destination = tmp_path / "final_holdout"

    shutil.copytree(source, destination)

    path = (
        destination
        / "evaluation"
        / "primary_hypothesis_tests.csv"
    )

    with path.open("ab") as stream:
        stream.write(b"\nCORRUPTED\n")

    settings = APISettings(archive_root=tmp_path)

    with TestClient(create_app(settings)) as client:

        response = client.get(
            statistics_url("EXP007")
        )

    assert response.status_code == 503
    assert response.json()["code"] == "archive_unavailable"
    assert str(tmp_path) not in response.text


@pytest.mark.parametrize(
    "method",
    ["POST", "PUT", "PATCH", "DELETE"],
)
def test_read_only_statistics(client, method):

    response = client.request(
        method,
        statistics_url("EXP007"),
    )

    assert response.status_code == 405


def test_openapi_statistics(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    path = schema["paths"][
        "/api/v1/experiments/{id}/statistics"
    ]

    assert set(path) == {"get"}

    operation = path["get"]

    assert operation["responses"]["200"][
        "content"
    ]["application/json"]["schema"]["$ref"].endswith(
        "/AnalyticsResponse"
    )

    assert "404" in operation["responses"]
    assert "422" in operation["responses"]
    assert "503" in operation["responses"]

    parameters = {
        item["name"]: item
        for item in operation["parameters"]
    }

    assert parameters["offset"]["schema"]["minimum"] == 0
    assert parameters["limit"]["schema"]["minimum"] == 1
    assert parameters["limit"]["schema"]["maximum"] == 1000
