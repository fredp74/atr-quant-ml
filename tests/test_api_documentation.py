"""BUILD 015 documentation regression tests."""

import hashlib
import importlib.util
import json

from pathlib import Path

import httpx
import pytest

from fastapi.testclient import TestClient

from atr_quant_ml.api.app import create_app


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "api"

PATHS = (
    "/health",
    "/api/v1/version",
    "/api/v1/experiments",
    "/api/v1/experiments/{id}",
    "/api/v1/experiments/{id}/datasets",
    "/api/v1/experiments/{id}/datasets/{name}",
    "/api/v1/experiments/{id}/metrics",
    "/api/v1/experiments/{id}/statistics",
    "/api/v1/experiments/{id}/charts",
    "/api/v1/experiments/{id}/charts/{name}",
    "/api/v1/experiments/{id}/integrity",
)


@pytest.fixture(scope="module")
def schema():
    return json.loads(
        (DOCS / "openapi.json").read_text(
            encoding="utf-8"
        )
    )


@pytest.fixture(scope="module")
def guide():
    return (DOCS / "README.md").read_text(
        encoding="utf-8"
    )


@pytest.fixture(scope="module")
def examples():
    spec = importlib.util.spec_from_file_location(
        "research_api_examples",
        DOCS / "examples.py",
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as instance:
        yield instance


# ==================================================
# OPENAPI CONTRACT
# ==================================================


def test_openapi_export_matches_application(schema):
    assert schema == create_app().openapi()


def test_openapi_export_matches_http(schema, client):
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert response.json() == schema


def test_openapi_version(schema):
    assert schema["openapi"] == "3.1.0"
    assert schema["info"]["version"] == "v1"


def test_openapi_exact_paths(schema):
    assert set(schema["paths"]) == set(PATHS)


@pytest.mark.parametrize("path", PATHS)
def test_documented_read_only_endpoint(
    schema, guide, path
):
    assert set(schema["paths"][path]) == {"get"}
    assert f"`{path}`" in guide


@pytest.mark.parametrize(
    "suffix",
    [
        "/datasets/{name}",
        "/metrics",
        "/statistics",
    ],
)
def test_documented_pagination(schema, suffix):
    path = "/api/v1/experiments/{id}" + suffix

    parameters = {
        parameter["name"]: parameter["schema"]
        for parameter in schema["paths"][path]["get"][
            "parameters"
        ]
    }

    assert parameters["offset"]["default"] == 0
    assert parameters["offset"]["minimum"] == 0

    assert parameters["limit"]["default"] == 100
    assert parameters["limit"]["minimum"] == 1
    assert parameters["limit"]["maximum"] == 1000


def test_documented_png_response(schema):
    path = (
        "/api/v1/experiments/{id}/charts/{name}"
    )

    content = schema["paths"][path]["get"][
        "responses"
    ]["200"]["content"]

    assert content["image/png"]["schema"] == {
        "type": "string",
        "format": "binary",
    }


# ==================================================
# DOCUMENTATION CONTENT
# ==================================================


@pytest.mark.parametrize(
    "statement",
    [
        "not prospective validation",
        "primary scientific objective was not achieved",
        "Incremental LSTM predictive value was not established",
        "not a security certification",
        "not publisher authenticity",
        "not archive readiness",
        "Original data provenance was not independently verified",
        "Public deployment requires a separate security review",
    ],
)
def test_documented_limitations(guide, statement):
    normalized = " ".join(guide.split())

    assert statement in normalized


def test_documentation_branding(guide):
    assert (
        "*A research project by "
        "[Algotradingresearch.com]"
        "(https://algotradingresearch.com)*"
    ) in guide


def test_documentation_specification_link(guide):
    assert (
        "../protocols/BUILD015_api_specification.md"
        in guide
    )

    assert (
        DOCS / "../protocols/BUILD015_api_specification.md"
    ).is_file()


def test_documentation_client_link(guide):
    assert "[example client](examples.py)" in guide
    assert "python docs/api/examples.py" in guide
    assert (DOCS / "examples.py").is_file()


# ==================================================
# INTEGRATION CLIENT
# ==================================================


@pytest.mark.parametrize("limit", [1, 3, 8, 1000])
def test_example_dataset_pagination(
    examples, client, limit
):
    rows = examples.fetch_dataset(
        client,
        "EXP007",
        "portfolio_metrics",
        limit=limit,
    )

    response = client.get(
        "/api/v1/experiments/EXP007/datasets/"
        "portfolio_metrics"
    )

    assert response.status_code == 200
    assert len(rows) == 8
    assert rows == response.json()["rows"]


@pytest.mark.parametrize(
    "limit",
    [0, -1, 1001, True, 1.5, "100"],
)
def test_example_invalid_pagination(
    examples, client, limit
):
    with pytest.raises(ValueError):
        examples.fetch_dataset(
            client,
            "EXP007",
            "portfolio_metrics",
            limit=limit,
        )


def test_example_unknown_dataset(examples, client):
    with pytest.raises(httpx.HTTPStatusError) as error:
        examples.fetch_dataset(
            client,
            "EXP007",
            "unknown_dataset",
        )

    assert error.value.response.status_code == 404


def test_example_verified_chart(examples, client):
    catalog = examples.get_json(
        client,
        "/api/v1/experiments/EXP007/charts",
    )

    chart = catalog["charts"][0]

    content = examples.fetch_verified_chart(
        client,
        chart,
    )

    assert len(content) == chart["size_bytes"]

    assert (
        hashlib.sha256(content).hexdigest()
        == chart["sha256"]
    )

    original = (
        ROOT
        / "docs"
        / "research"
        / "final_holdout"
        / chart["source"]
    )

    assert content == original.read_bytes()


def test_example_invalid_chart_checksum(
    examples, client
):
    catalog = examples.get_json(
        client,
        "/api/v1/experiments/EXP007/charts",
    )

    chart = dict(catalog["charts"][0])
    chart["sha256"] = "0" * 64

    with pytest.raises(
        RuntimeError,
        match="Chart checksum mismatch",
    ):
        examples.fetch_verified_chart(
            client,
            chart,
        )


def test_example_invalid_chart_size(
    examples, client
):
    catalog = examples.get_json(
        client,
        "/api/v1/experiments/EXP007/charts",
    )

    chart = dict(catalog["charts"][0])
    chart["size_bytes"] += 1

    with pytest.raises(
        RuntimeError,
        match="Chart size mismatch",
    ):
        examples.fetch_verified_chart(
            client,
            chart,
        )


def test_example_external_chart_url(
    examples, client
):
    chart = {
        "url": "https://untrusted.example/chart.png"
    }

    with pytest.raises(
        ValueError,
        match="Invalid chart URL",
    ):
        examples.fetch_verified_chart(
            client,
            chart,
        )


def test_example_complete_execution(
    examples, client, capsys
):
    examples.run_example(client)

    output = capsys.readouterr().out

    assert "Research experiments: 5" in output
    assert "Portfolio metrics rows: 8" in output
    assert "Statistical hypotheses: 7" in output
    assert "Prospective validation: False" in output
    assert "Archive checksums valid: True" in output
    assert "Archive coverage complete: True" in output
    assert "Research API integration: PASS" in output
