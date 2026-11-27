"""BUILD 015 real HTTP integration tests."""

import hashlib
import json
import socket
import subprocess
import sys
import time

from pathlib import Path

import httpx
import pytest


ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ROOT / "docs" / "research"
BASE = "/api/v1/experiments"

EXPERIMENTS = [
    "EXP003-ROBUSTNESS",
    "EXP004",
    "EXP005",
    "EXP006",
    "EXP007",
]


@pytest.fixture(scope="module")
def live_client(tmp_path_factory):

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    log_path = (
        tmp_path_factory.mktemp("uvicorn")
        / "server.log"
    )

    with log_path.open("w", encoding="utf-8") as log:

        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "atr_quant_ml.api.app:create_app",
                "--factory",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "info",
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

        try:
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}",
                timeout=30,
                trust_env=False,
            ) as client:

                deadline = time.monotonic() + 30

                while time.monotonic() < deadline:

                    if process.poll() is not None:
                        pytest.fail(
                            log_path.read_text(
                                encoding="utf-8",
                                errors="replace",
                            )
                        )

                    try:
                        response = client.get(
                            "/health", timeout=1
                        )

                        if response.status_code == 200:
                            break

                    except httpx.RequestError:
                        pass

                    time.sleep(0.1)

                else:
                    pytest.fail("Uvicorn startup timeout")

                yield client

        finally:
            if process.poll() is None:
                process.terminate()

                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


def test_live_health(live_client):
    response = live_client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["read_only"] is True


def test_live_version(live_client):
    response = live_client.get("/api/v1/version")

    assert response.status_code == 200
    assert response.json()["api_version"] == "v1"
    assert response.json()["build"] == "015"
    assert response.json()["research_only"] is True


@pytest.mark.parametrize(
    "path",
    ["/docs", "/redoc"],
)
def test_live_documentation(live_client, path):
    response = live_client.get(path)

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_live_openapi(live_client):
    response = live_client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert len(paths) == 11

    for operations in paths.values():
        assert set(operations) == {"get"}


def test_live_experiment_catalog(live_client):
    response = live_client.get(BASE)

    assert response.status_code == 200

    payload = response.json()

    assert payload["count"] == 5

    assert {
        item["experiment_id"]
        for item in payload["experiments"]
    } == set(EXPERIMENTS)


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_live_experiment_detail(live_client, experiment):
    response = live_client.get(f"{BASE}/{experiment}")

    assert response.status_code == 200

    payload = response.json()

    assert payload["experiment_id"] == experiment
    assert payload["prospective_validation"] is False
    assert payload["limitations"]


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_live_dataset_catalog(live_client, experiment):
    response = live_client.get(
        f"{BASE}/{experiment}/datasets"
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["count"] > 0
    assert payload["count"] == len(payload["datasets"])


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_live_metrics(live_client, experiment):
    response = live_client.get(
        f"{BASE}/{experiment}/metrics"
    )

    assert response.status_code == 200

    payload = response.json()

    available = experiment in {
        "EXP004", "EXP006", "EXP007"
    }

    assert payload["available"] is available

    if available:
        assert payload["data"]["count"] > 0
        assert payload["reason"] is None
    else:
        assert payload["data"] is None
        assert payload["reason"]


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_live_statistics(live_client, experiment):
    response = live_client.get(
        f"{BASE}/{experiment}/statistics",
        params={"limit": 1},
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["available"] is True
    assert payload["data"]["count"] == 1


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_live_integrity(live_client, experiment):
    response = live_client.get(
        f"{BASE}/{experiment}/integrity"
    )

    assert response.status_code == 200
    assert response.json()["checksums_valid"] is True


def test_live_all_dataset_rows(live_client):

    dataset_count = 0
    row_count = 0

    for experiment in EXPERIMENTS:

        response = live_client.get(
            f"{BASE}/{experiment}/datasets"
        )

        assert response.status_code == 200

        for dataset in response.json()["datasets"]:

            name = dataset["name"]
            total = dataset["total"]

            received = 0

            for offset in range(0, total, 1000):

                response = live_client.get(
                    f"{BASE}/{experiment}/datasets/{name}",
                    params={
                        "offset": offset,
                        "limit": 1000,
                    },
                )

                assert response.status_code == 200

                page = response.json()

                assert page["offset"] == offset
                assert page["total"] == total
                assert page["sha256"] == dataset["sha256"]
                assert page["columns"] == dataset["columns"]

                assert page["count"] == min(
                    1000, total - offset
                )

                assert page["count"] == len(page["rows"])

                json.dumps(page, allow_nan=False)

                for row in page["rows"]:
                    assert list(row) == page["columns"]

                received += page["count"]

            assert received == total

            dataset_count += 1
            row_count += received

    assert dataset_count == 33
    assert row_count == 14475

    print("Datasets verified:", dataset_count)
    print("Rows delivered:", row_count)


def test_live_all_chart_bytes(live_client):

    chart_count = 0
    byte_count = 0

    for experiment in EXPERIMENTS:

        detail = live_client.get(
            f"{BASE}/{experiment}"
        )

        assert detail.status_code == 200

        archive = detail.json()["archive"]

        response = live_client.get(
            f"{BASE}/{experiment}/charts"
        )

        assert response.status_code == 200

        for chart in response.json()["charts"]:

            image = live_client.get(chart["url"])

            assert image.status_code == 200
            assert image.headers["content-type"] == "image/png"

            original = (
                ARCHIVES / archive / chart["source"]
            ).read_bytes()

            assert image.content == original

            digest = hashlib.sha256(
                image.content
            ).hexdigest()

            assert digest == chart["sha256"]
            assert image.headers["etag"] == f'"{digest}"'

            assert len(image.content) == chart["size_bytes"]

            chart_count += 1
            byte_count += len(image.content)

    assert chart_count == 67
    assert byte_count == 29602036

    print("Charts delivered:", chart_count)
    print("PNG bytes delivered:", byte_count)


@pytest.mark.parametrize(
    "params",
    [
        {"offset": -1},
        {"limit": 0},
        {"limit": 1001},
        {"limit": "invalid"},
    ],
)
def test_live_invalid_pagination(live_client, params):

    response = live_client.get(
        f"{BASE}/EXP007/metrics",
        params=params,
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "path",
    [
        f"{BASE}/UNKNOWN",
        f"{BASE}/EXP007/datasets/UNKNOWN",
        f"{BASE}/EXP007/charts/UNKNOWN",
    ],
)
def test_live_unknown_resource(live_client, path):

    response = live_client.get(path)

    assert response.status_code == 404

    assert response.json()["code"] == "resource_not_found"


@pytest.mark.parametrize(
    "method",
    ["POST", "PUT", "PATCH", "DELETE"],
)
def test_live_read_only(live_client, method):

    response = live_client.request(
        method,
        f"{BASE}/EXP007",
    )

    assert response.status_code == 405
