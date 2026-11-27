"""Tests for the ATR Quant ML API foundation."""

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from atr_quant_ml.api.app import create_app
from atr_quant_ml.api.settings import APISettings


def test_default_settings():
    settings = APISettings()
    assert settings.build == "015"
    assert settings.api_version == "v1"
    assert settings.package_version == "0.1.0"


def test_default_host():
    assert APISettings().host == "127.0.0.1"


def test_default_port():
    assert APISettings().port == 8000


def test_default_pagination():
    settings = APISettings()
    assert settings.default_limit == 100
    assert settings.maximum_limit == 1000


def test_read_only_settings():
    settings = APISettings()
    assert settings.read_only is True
    assert settings.research_only is True


def test_settings_are_immutable():
    settings = APISettings()

    with pytest.raises(ValidationError):
        settings.port = 9000


def test_invalid_port():
    with pytest.raises(ValidationError):
        APISettings(port=0)


def test_unknown_setting():
    with pytest.raises(ValidationError):
        APISettings(unknown_parameter=True)


def test_custom_archive_root(tmp_path):
    settings = APISettings(archive_root=tmp_path)
    assert settings.archive_root == tmp_path


def test_application_factory():
    app = create_app()
    assert isinstance(app, FastAPI)


def test_independent_application_instances():
    first = create_app()
    second = create_app()

    assert first is not second
    assert first.state.settings is not second.state.settings


def test_custom_settings_injection(tmp_path):
    settings = APISettings(archive_root=tmp_path)
    app = create_app(settings)

    assert app.state.settings is settings


def test_openapi_schema():
    with TestClient(create_app()) as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    assert response.json()["info"]["version"] == "v1"


def test_swagger_documentation():
    with TestClient(create_app()) as client:
        response = client.get("/docs")

    assert response.status_code == 200


def test_redoc_documentation():
    with TestClient(create_app()) as client:
        response = client.get("/redoc")

    assert response.status_code == 200


def test_unknown_endpoint():
    with TestClient(create_app()) as client:
        response = client.get("/unknown-resource")

    assert response.status_code == 404
