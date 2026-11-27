"""HTTP contract tests for archived research charts."""

import hashlib
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from atr_quant_ml.api.app import create_app
from atr_quant_ml.api.registry import list_experiments
from atr_quant_ml.api.repository import ArchiveRepository
from atr_quant_ml.api.schemas import ChartCatalog
from atr_quant_ml.api.settings import APISettings


ROOT = Path("docs/research").resolve()

PREFIX = "/api/v1/experiments"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

EXPERIMENTS = list_experiments()

EXPECTED_COUNTS = {
    "EXP003-ROBUSTNESS": 7,
    "EXP004": 12,
    "EXP005": 24,
    "EXP006": 12,
    "EXP007": 12,
}

CHARTS = [
    (experiment.experiment_id, Path(relative).stem)
    for experiment in EXPERIMENTS
    for relative in experiment.charts
]

SAMPLE_ID = "EXP007"
SAMPLE_NAME = "EXP007_01_executive_summary"

SAMPLE_URL = (
    f"{PREFIX}/{SAMPLE_ID}/charts/{SAMPLE_NAME}"
)


@pytest.fixture(scope="module")
def repository():
    return ArchiveRepository(ROOT)


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as instance:
        yield instance


@pytest.fixture
def isolated_archive(tmp_path, repository):

    experiment = repository.experiment(SAMPLE_ID)

    source = ROOT / experiment.archive
    destination = tmp_path / experiment.archive

    shutil.copytree(source, destination)

    chart_path = (
        destination / experiment.chart_path(SAMPLE_NAME)
    )

    settings = APISettings(archive_root=tmp_path)

    with TestClient(create_app(settings)) as instance:
        yield instance, chart_path, destination


def test_registered_chart_count():

    assert len(CHARTS) == 67


@pytest.mark.parametrize(
    "experiment_id",
    EXPECTED_COUNTS,
)
def test_chart_catalog(
    client,
    repository,
    experiment_id,
):

    response = client.get(
        f"{PREFIX}/{experiment_id}/charts"
    )

    assert response.status_code == 200

    assert response.headers["content-type"].startswith(
        "application/json"
    )

    catalog = ChartCatalog.model_validate(
        response.json()
    )

    assert catalog.experiment_id == experiment_id

    assert catalog.count == EXPECTED_COUNTS[
        experiment_id
    ]

    assert tuple(
        item.name for item in catalog.charts
    ) == repository.charts(experiment_id)


@pytest.mark.parametrize(
    "experiment_id,name",
    CHARTS,
)
def test_chart_binary_contract(
    client,
    repository,
    experiment_id,
    name,
):

    definition = repository.experiment(experiment_id)

    relative = definition.chart_path(name)

    original = (
        ROOT / definition.archive / relative
    ).read_bytes()

    expected_digest = hashlib.sha256(
        original
    ).hexdigest()

    url = f"{PREFIX}/{experiment_id}/charts/{name}"

    response = client.get(url)

    assert response.status_code == 200

    assert response.headers["content-type"] == "image/png"

    assert response.content.startswith(PNG_SIGNATURE)

    assert response.content == original

    assert hashlib.sha256(
        response.content
    ).hexdigest() == expected_digest

    assert response.headers["etag"] == (
        f'"{expected_digest}"'
    )

    assert int(
        response.headers["content-length"]
    ) == len(original)

    assert response.headers[
        "x-content-type-options"
    ] == "nosniff"

    assert response.headers["cache-control"] == "no-cache"


@pytest.mark.parametrize(
    "experiment_id",
    EXPECTED_COUNTS,
)
def test_catalog_resource_parity(
    client,
    repository,
    experiment_id,
):

    response = client.get(
        f"{PREFIX}/{experiment_id}/charts"
    )

    assert response.status_code == 200

    catalog = ChartCatalog.model_validate(
        response.json()
    )

    definition = repository.experiment(experiment_id)

    for item in catalog.charts:

        assert item.source == definition.chart_path(
            item.name
        )

        assert item.media_type == "image/png"

        assert item.url == (
            f"{PREFIX}/{experiment_id}/charts/{item.name}"
        )

        image = client.get(item.url)

        assert image.status_code == 200

        assert item.size_bytes == len(image.content)

        assert item.sha256 == hashlib.sha256(
            image.content
        ).hexdigest()

        assert image.headers["etag"] == (
            f'"{item.sha256}"'
        )


@pytest.mark.parametrize(
    "url",
    [
        f"{PREFIX}/UNKNOWN/charts",
        f"{PREFIX}/UNKNOWN/charts/unknown",
        f"{PREFIX}/EXP007/charts/unknown",
        f"{PREFIX}/EXP007/charts/metadata",
        f"{PREFIX}/EXP007/charts/SHA256SUMS",
        f"{PREFIX}/EXP007/charts/{SAMPLE_NAME}.png",
        f"{PREFIX}/exp007/charts/{SAMPLE_NAME}",
        f"{PREFIX}/EXP007/charts/{SAMPLE_NAME.lower()}",
    ],
)
def test_unknown_chart_resource(client, url):

    response = client.get(url)

    assert response.status_code == 404

    assert response.json() == {
        "code": "resource_not_found",
        "message": "Unknown experiment or research resource.",
    }


@pytest.mark.parametrize(
    "name",
    [
        "%2e%2e%2fSHA256SUMS.txt",
        "%2e%2e%5cSHA256SUMS.txt",
        "C%3A%5cWindows%5cwin.ini",
        "%2fetc%2fpasswd",
    ],
)
def test_chart_path_traversal(client, name):

    response = client.get(
        f"{PREFIX}/EXP007/charts/{name}"
    )

    assert response.status_code == 404

    assert not response.content.startswith(
        PNG_SIGNATURE
    )


@pytest.mark.parametrize(
    "method",
    ["POST", "PUT", "PATCH", "DELETE"],
)
@pytest.mark.parametrize(
    "url",
    [
        f"{PREFIX}/EXP007/charts",
        SAMPLE_URL,
    ],
)
def test_chart_read_only(client, method, url):

    response = client.request(method, url)

    assert response.status_code == 405


def assert_archive_unavailable(response):

    assert response.status_code == 503

    assert response.json() == {
        "code": "archive_unavailable",
        "message": "Research archive unavailable or invalid.",
    }


@pytest.mark.parametrize(
    "url",
    [
        f"{PREFIX}/EXP007/charts",
        SAMPLE_URL,
    ],
)
def test_corrupted_chart(isolated_archive, url):

    client, chart_path, _ = isolated_archive

    chart_path.write_bytes(
        chart_path.read_bytes() + b"corruption"
    )

    assert_archive_unavailable(client.get(url))


@pytest.mark.parametrize(
    "url",
    [
        f"{PREFIX}/EXP007/charts",
        SAMPLE_URL,
    ],
)
def test_missing_chart(isolated_archive, url):

    client, chart_path, _ = isolated_archive

    chart_path.unlink()

    assert_archive_unavailable(client.get(url))


@pytest.mark.parametrize(
    "url",
    [
        f"{PREFIX}/EXP007/charts",
        SAMPLE_URL,
    ],
)
def test_missing_manifest(isolated_archive, url):

    client, _, archive = isolated_archive

    (archive / "SHA256SUMS.txt").unlink()

    assert_archive_unavailable(client.get(url))


def test_invalid_png_with_matching_checksum(
    isolated_archive,
):

    client, chart_path, archive = isolated_archive

    data = b"not a PNG image"

    chart_path.write_bytes(data)

    relative = chart_path.relative_to(
        archive
    ).as_posix()

    digest = hashlib.sha256(data).hexdigest()

    manifest = archive / "SHA256SUMS.txt"

    lines = manifest.read_text(
        encoding="utf-8"
    ).splitlines()

    matches = [
        index
        for index, line in enumerate(lines)
        if line.endswith(f"  {relative}")
    ]

    assert len(matches) == 1

    lines[matches[0]] = f"{digest}  {relative}"

    manifest.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    assert_archive_unavailable(
        client.get(SAMPLE_URL)
    )


def test_chart_openapi_catalog(client):

    paths = client.get("/openapi.json").json()["paths"]

    operation = paths[
        f"{PREFIX}/{{id}}/charts"
    ]["get"]

    responses = operation["responses"]

    assert "application/json" in responses["200"]["content"]

    assert "404" in responses
    assert "503" in responses


def test_chart_openapi_binary(client):

    paths = client.get("/openapi.json").json()["paths"]

    operation = paths[
        f"{PREFIX}/{{id}}/charts/{{name}}"
    ]["get"]

    responses = operation["responses"]

    content = responses["200"]["content"]

    assert set(content) == {"image/png"}

    assert content["image/png"]["schema"] == {
        "type": "string",
        "format": "binary",
    }

    assert "ETag" in responses["200"]["headers"]

    assert "404" in responses
    assert "503" in responses


def test_complete_rest_endpoint_count(client):

    paths = client.get("/openapi.json").json()["paths"]

    assert len(paths) == 11

    for operations in paths.values():
        assert set(operations) == {"get"}


def test_conditional_request_rechecks_resource(client):

    original = client.get(SAMPLE_URL)

    assert original.status_code == 200

    response = client.get(
        SAMPLE_URL,
        headers={
            "If-None-Match": original.headers["etag"]
        },
    )

    assert response.status_code == 200
    assert response.content == original.content
