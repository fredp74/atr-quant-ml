"""HTTP tests for system endpoints."""

import pytest

from fastapi.testclient import TestClient

from atr_quant_ml.api.app import create_app
from atr_quant_ml.api.settings import APISettings
from atr_quant_ml.api.schemas import (
    HealthResponse,
    VersionResponse,
)


@pytest.fixture
def client():
    with TestClient(create_app()) as instance:
        yield instance


def test_health_status(client):
    assert client.get("/health").status_code == 200


def test_health_payload(client):
    assert client.get("/health").json() == {
        "status": "ok",
        "service": "ATR Quant ML Research API",
        "read_only": True,
    }


def test_health_content_type(client):
    response = client.get("/health")
    assert response.headers["content-type"].startswith(
        "application/json"
    )


def test_health_schema(client):
    result = HealthResponse.model_validate(
        client.get("/health").json()
    )
    assert result.read_only is True


def test_version_status(client):
    assert client.get("/api/v1/version").status_code == 200


def test_version_payload(client):
    assert client.get("/api/v1/version").json() == {
        "api_version": "v1",
        "package_version": "0.1.0",
        "build": "015",
        "organization": "AlgoTradingResearch",
        "research_only": True,
    }


def test_version_schema(client):
    result = VersionResponse.model_validate(
        client.get("/api/v1/version").json()
    )
    assert result.research_only is True


def test_version_content_type(client):
    response = client.get("/api/v1/version")
    assert response.headers["content-type"].startswith(
        "application/json"
    )


def test_custom_service_title():
    settings = APISettings(title="Custom Research API")

    with TestClient(create_app(settings)) as client:
        response = client.get("/health")

    assert response.json()["service"] == "Custom Research API"


def test_custom_organization():
    settings = APISettings(
        organization="Test Organization"
    )

    with TestClient(create_app(settings)) as client:
        response = client.get("/api/v1/version")

    assert response.json()["organization"] == (
        "Test Organization"
    )


def test_health_without_archive(tmp_path):
    settings = APISettings(
        archive_root=tmp_path / "missing"
    )

    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 200


def test_openapi_system_paths(client):
    schema = client.get("/openapi.json").json()

    assert "/health" in schema["paths"]
    assert "/api/v1/version" in schema["paths"]


@pytest.mark.parametrize(
    "path",
    ["/health", "/api/v1/version"],
)
@pytest.mark.parametrize(
    "method",
    ["POST", "PUT", "PATCH", "DELETE"],
)
def test_write_methods_rejected(client, path, method):
    response = client.request(method, path)
    assert response.status_code == 405
