"""ATR Quant ML Research API integration example."""

import hashlib

import httpx


BASE_URL = "http://127.0.0.1:8000"
BASE_PATH = "/api/v1/experiments"


def get_json(client, path, **params):
    response = client.get(path, params=params)
    response.raise_for_status()
    return response.json()


def fetch_dataset(client, experiment, dataset, limit=100):
    """Retrieve every page of a registered dataset."""

    if type(limit) is not int or not 1 <= limit <= 1000:
        raise ValueError("Invalid page size")

    path = f"{BASE_PATH}/{experiment}/datasets/{dataset}"

    rows = []
    offset = 0
    expected_total = None
    expected_digest = None
    expected_columns = None

    while True:
        page = get_json(
            client,
            path,
            offset=offset,
            limit=limit,
        )

        if expected_total is None:
            expected_total = page["total"]
            expected_digest = page["sha256"]
            expected_columns = page["columns"]

        if (
            page["experiment_id"] != experiment
            or page["dataset"] != dataset
            or page["total"] != expected_total
            or page["sha256"] != expected_digest
            or page["columns"] != expected_columns
            or page["offset"] != offset
            or page["limit"] != limit
        ):
            raise RuntimeError(
                "Inconsistent dataset response"
            )

        expected_count = min(
            limit,
            max(0, expected_total - offset),
        )

        if (
            page["count"] != len(page["rows"])
            or page["count"] != expected_count
        ):
            raise RuntimeError("Invalid page size")

        for row in page["rows"]:
            if list(row) != expected_columns:
                raise RuntimeError("Invalid row schema")

        rows.extend(page["rows"])

        if len(rows) == expected_total:
            return rows

        if not page["rows"]:
            raise RuntimeError("Incomplete dataset")

        offset += page["count"]


def fetch_verified_chart(client, chart):
    """Retrieve and verify original PNG bytes."""

    url = chart["url"]

    if not url.startswith(BASE_PATH + "/"):
        raise ValueError("Invalid chart URL")

    response = client.get(url)
    response.raise_for_status()

    if response.headers["content-type"] != "image/png":
        raise RuntimeError("Unexpected media type")

    content = response.content
    digest = hashlib.sha256(content).hexdigest()

    if digest != chart["sha256"]:
        raise RuntimeError("Chart checksum mismatch")

    if len(content) != chart["size_bytes"]:
        raise RuntimeError("Chart size mismatch")

    if response.headers.get("etag") != f'"{digest}"':
        raise RuntimeError("Chart ETag mismatch")

    if not content.startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError("Invalid PNG signature")

    return content


def run_example(client):
    """Demonstrate read-only research integration."""

    health = get_json(client, "/health")
    version = get_json(client, "/api/v1/version")

    print("Service status:", health["status"])
    print("API version:", version["api_version"])
    print("Build:", version["build"])

    catalog = get_json(client, BASE_PATH)

    print("\nResearch experiments:", catalog["count"])

    for experiment in catalog["experiments"]:
        print(
            experiment["experiment_id"],
            "-",
            experiment["title"],
        )

    experiment = "EXP007"

    detail = get_json(
        client,
        f"{BASE_PATH}/{experiment}",
    )

    print(
        "\nProspective validation:",
        detail["prospective_validation"],
    )

    rows = fetch_dataset(
        client,
        experiment,
        "portfolio_metrics",
        limit=3,
    )

    print("Portfolio metrics rows:", len(rows))

    for row in rows:
        print(row)

    statistics = get_json(
        client,
        f"{BASE_PATH}/{experiment}/statistics",
    )

    print(
        "\nStatistical hypotheses:",
        statistics["data"]["total"],
    )

    integrity = get_json(
        client,
        f"{BASE_PATH}/{experiment}/integrity",
    )

    print(
        "Archive checksums valid:",
        integrity["checksums_valid"],
    )

    print(
        "Archive coverage complete:",
        integrity["coverage_complete"],
    )

    if not integrity["checksums_valid"]:
        raise RuntimeError("Archive integrity failure")

    charts = get_json(
        client,
        f"{BASE_PATH}/{experiment}/charts",
    )

    chart = charts["charts"][0]

    content = fetch_verified_chart(client, chart)

    print("\nVerified chart:", chart["name"])
    print("PNG bytes:", len(content))
    print("SHA-256:", chart["sha256"])

    print("\nResearch API integration: PASS")


def main():
    with httpx.Client(
        base_url=BASE_URL,
        timeout=30,
        trust_env=False,
    ) as client:
        run_example(client)


if __name__ == "__main__":
    main()
