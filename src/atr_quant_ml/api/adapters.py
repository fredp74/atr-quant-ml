"""Adapters between archive records and public contracts."""

from atr_quant_ml.api.schemas import (
    DatasetInfo,
    DatasetResponse,
)


def dataset_response(record: dict) -> DatasetResponse:

    return DatasetResponse(
        experiment_id=record["experiment_id"],
        dataset=record["name"],
        source=record["source"],
        sha256=record["sha256"],
        columns=record["columns"],
        total=record["total_rows"],
        offset=record["offset"],
        limit=record["limit"],
        count=record["returned_rows"],
        rows=record["rows"],
    )


def dataset_info(record: dict) -> DatasetInfo:

    return DatasetInfo(
        name=record["name"],
        source=record["source"],
        sha256=record["sha256"],
        columns=record["columns"],
        total=record["total_rows"],
    )
