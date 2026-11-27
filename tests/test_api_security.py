"""BUILD 015 security regression tests."""

import pytest

from fastapi.testclient import TestClient
from pydantic import ValidationError

from atr_quant_ml.api.app import create_app
from atr_quant_ml.api.settings import APISettings


BASE = "/api/v1/experiments"


@pytest.fixture
def client():
    with TestClient(create_app()) as instance:
        yield instance


# ==================================================
# SETTINGS VALIDATION
# ==================================================


@pytest.mark.parametrize(
    "values",
    [
        {"read_only": False},
        {"research_only": False},
        {"host": "0.0.0.0"},
        {"host": "192.168.1.100"},
        {"api_version": "v2"},
        {"default_limit": 2000},
        {"default_limit": 50},
        {"maximum_limit": 5000},
        {"maximum_limit": 500},
        {"default_limit": 500, "maximum_limit": 100},
        {"port": 0},
        {"port": 65536},
        {"unknown_setting": True},
    ],
)
def test_invalid_security_settings(values):
    with pytest.raises(ValidationError):
        APISettings(**values)


def test_allowed_local_configuration(tmp_path):
    settings = APISettings(
        archive_root=tmp_path,
        port=9000,
        title="Local Research API",
        organization="Test Organization",
    )

    assert settings.host == "127.0.0.1"
    assert settings.port == 9000
    assert settings.archive_root == tmp_path
    assert settings.read_only is True
    assert settings.research_only is True
    assert settings.default_limit == 100
    assert settings.maximum_limit == 1000


def test_debug_disabled():
    assert create_app().debug is False


# ==================================================
# SECURITY HEADERS
# ==================================================


def assert_security_headers(response):
    assert (
        response.headers["x-content-type-options"]
        == "nosniff"
    )

    assert (
        response.headers["x-frame-options"]
        == "DENY"
    )

    assert (
        response.headers["referrer-policy"]
        == "no-referrer"
    )


@pytest.mark.parametrize(
    "path,status",
    [
        ("/health", 200),
        ("/api/v1/version", 200),
        (BASE, 200),
        (f"{BASE}/EXP007", 200),
        (f"{BASE}/EXP007/datasets", 200),
        (f"{BASE}/EXP007/metrics", 200),
        (f"{BASE}/EXP007/statistics", 200),
        (f"{BASE}/EXP007/integrity", 200),
        (f"{BASE}/EXP007/charts", 200),
        (f"{BASE}/UNKNOWN", 404),
        ("/unknown", 404),
        (f"{BASE}/EXP007/metrics?limit=0", 422),
        ("/docs", 200),
        ("/redoc", 200),
        ("/openapi.json", 200),
    ],
)
def test_security_headers(client, path, status):
    response = client.get(path)

    assert response.status_code == status
    assert_security_headers(response)

    assert (
        response.headers["cache-control"]
        == "no-store"
    )


def test_chart_security_headers(client):
    catalog = client.get(
        f"{BASE}/EXP007/charts"
    ).json()

    chart = catalog["charts"][0]

    response = client.get(chart["url"])

    assert response.status_code == 200
    assert_security_headers(response)

    assert (
        response.headers["cache-control"]
        == "no-cache"
    )

    assert (
        response.headers["etag"]
        == f'"{chart["sha256"]}"'
    )

    assert response.headers["content-type"] == "image/png"


# ==================================================
# CORS POLICY
# ==================================================


@pytest.mark.parametrize(
    "origin",
    [
        "https://untrusted.example",
        "null",
        "http://localhost:3000",
    ],
)
def test_no_cross_origin_permission(client, origin):
    response = client.get(
        "/health",
        headers={"Origin": origin},
    )

    assert response.status_code == 200

    assert (
        "access-control-allow-origin"
        not in response.headers
    )

    assert (
        "access-control-allow-credentials"
        not in response.headers
    )


def test_cross_origin_preflight(client):
    response = client.options(
        "/health",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 405

    assert (
        "access-control-allow-origin"
        not in response.headers
    )

    assert_security_headers(response)


# ==================================================
# READ-ONLY POLICY
# ==================================================


@pytest.mark.parametrize(
    "method",
    ["POST", "PUT", "PATCH", "DELETE"],
)
def test_write_methods_security(client, method):
    response = client.request(
        method,
        f"{BASE}/EXP007",
    )

    assert response.status_code == 405
    assert_security_headers(response)


# ==================================================
# CONTROLLED INTERNAL ERRORS
# ==================================================


def test_internal_error_sanitization():
    app = create_app()

    @app.get("/__test_internal_error")
    def internal_error():
        raise RuntimeError(
            "ATR_SECRET_SENTINEL "
            "C:/private/credentials.txt"
        )

    with TestClient(
        app,
        raise_server_exceptions=False,
    ) as client:

        response = client.get(
            "/__test_internal_error"
        )

    assert response.status_code == 500

    assert response.json() == {
        "code": "internal_error",
        "message": "An internal server error occurred.",
    }

    assert "ATR_SECRET_SENTINEL" not in response.text
    assert "credentials.txt" not in response.text
    assert "Traceback" not in response.text

    assert_security_headers(response)

    assert (
        response.headers["cache-control"]
        == "no-store"
    )


def test_missing_archive_error_sanitization(tmp_path):
    app = create_app(
        APISettings(
            archive_root=tmp_path / "private_archive"
        )
    )

    with TestClient(app) as client:
        response = client.get(
            f"{BASE}/EXP007/metrics"
        )

    assert response.status_code == 503

    assert response.json() == {
        "code": "archive_unavailable",
        "message": "Research archive unavailable or invalid.",
    }

    assert "private_archive" not in response.text
    assert str(tmp_path) not in response.text

    assert_security_headers(response)


# ==================================================
# RESOURCE ALLOWLIST
# ==================================================


@pytest.mark.parametrize(
    "resource",
    [
        "SHA256SUMS.txt",
        "metadata.json",
        "credentials",
        "C%3A%5Cprivate%5Ccredentials.txt",
        "%2e%2e%5cSHA256SUMS.txt",
        "%2e%2e%2fSHA256SUMS.txt",
    ],
)
def test_unregistered_resource_rejected(client, resource):
    response = client.get(
        f"{BASE}/EXP007/datasets/{resource}"
    )

    assert response.status_code == 404
    assert_security_headers(response)


def test_production_has_no_probe_routes(client):
    schema = client.get("/openapi.json").json()

    assert len(schema["paths"]) == 11

    for path, operations in schema["paths"].items():
        assert "__test" not in path
        assert "__security_probe" not in path
        assert set(operations) == {"get"}
