"""Read-only scientific experiment endpoints."""

from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response

from atr_quant_ml.api.adapters import (
    dataset_info,
    dataset_response,
)
from atr_quant_ml.api.errors import ResearchAPIError
from atr_quant_ml.api.integrity import ArchiveIntegrityError
from atr_quant_ml.api.repository import ArchiveRepository
from atr_quant_ml.api.schemas import (
    AnalyticsResponse,
    ChartCatalog,
    ChartInfo,
    DatasetCatalog,
    DatasetResponse,
    ErrorResponse,
    ExperimentDetail,
    ExperimentList,
    IntegrityResponse,
)


router = APIRouter(
    prefix="/api/v1/experiments",
    tags=["Research Experiments"],
    responses={
        404: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)


Offset = Annotated[int, Query(ge=0)]
Limit = Annotated[int, Query(ge=1, le=1000)]


def get_repository(request: Request) -> ArchiveRepository:

    return ArchiveRepository(
        request.app.state.settings.archive_root
    )


@contextmanager
def archive_access():

    try:
        yield

    except KeyError:
        raise ResearchAPIError(
            404,
            "resource_not_found",
            "Unknown experiment or research resource.",
        ) from None

    except (ArchiveIntegrityError, OSError):
        raise ResearchAPIError(
            503,
            "archive_unavailable",
            "Research archive unavailable or invalid.",
        ) from None


@router.get(
    "",
    response_model=ExperimentList,
    summary="List research experiments",
)
def experiments(request: Request) -> ExperimentList:

    with archive_access():
        repository = get_repository(request)

        items = [
            experiment.summary()
            for experiment in repository.experiments()
        ]

        return ExperimentList(
            count=len(items),
            experiments=items,
        )


@router.get(
    "/{id}",
    response_model=ExperimentDetail,
    summary="Research experiment details",
)
def experiment(
    id: str,
    request: Request,
) -> ExperimentDetail:

    with archive_access():
        repository = get_repository(request)
        definition = repository.experiment(id)

        return ExperimentDetail(
            **definition.summary().model_dump(),
            description=definition.description,
            limitations=list(definition.limitations),
            metadata=repository.metadata(id),
        )


@router.get(
    "/{id}/datasets",
    response_model=DatasetCatalog,
    summary="List archived datasets",
)
def datasets(
    id: str,
    request: Request,
) -> DatasetCatalog:

    with archive_access():
        repository = get_repository(request)

        items = [
            dataset_info(
                repository.dataset(
                    id,
                    name,
                    offset=0,
                    limit=1,
                )
            )
            for name in repository.datasets(id)
        ]

        return DatasetCatalog(
            experiment_id=id,
            count=len(items),
            datasets=items,
        )


@router.get(
    "/{id}/datasets/{name}",
    response_model=DatasetResponse,
    summary="Read an archived dataset",
)
def dataset(
    id: str,
    name: str,
    request: Request,
    offset: Offset = 0,
    limit: Limit = 100,
) -> DatasetResponse:

    with archive_access():
        repository = get_repository(request)

        record = repository.dataset(
            id,
            name,
            offset=offset,
            limit=limit,
        )

        return dataset_response(record)


@router.get(
    "/{id}/integrity",
    response_model=IntegrityResponse,
    summary="Verify research archive integrity",
)
def integrity(
    id: str,
    request: Request,
) -> IntegrityResponse:

    with archive_access():
        repository = get_repository(request)

        return repository.integrity(id)


@router.get(
    "/{id}/metrics",
    response_model=AnalyticsResponse,
    summary="Archived economic performance metrics",
)
def metrics(
    id: str,
    request: Request,
    offset: Offset = 0,
    limit: Limit = 100,
) -> AnalyticsResponse:

    with archive_access():
        repository = get_repository(request)

        record = repository.metrics(
            id,
            offset=offset,
            limit=limit,
        )

        if record is None:
            return AnalyticsResponse(
                experiment_id=id,
                available=False,
                reason=(
                    "No dedicated economic metrics "
                    "dataset is archived for this experiment."
                ),
                data=None,
            )

        return AnalyticsResponse(
            experiment_id=id,
            available=True,
            reason=None,
            data=dataset_response(record),
        )


@router.get(
    "/{id}/statistics",
    response_model=AnalyticsResponse,
    summary="Archived statistical inference results",
    description=(
        "Returns the registered statistical results "
        "without recalculation. Native columns, adjusted "
        "p-values, confidence intervals, statistical "
        "decisions and missing values are preserved. "
        "Results are historical and do not establish "
        "future profitability."
    ),
)
def statistics(
    id: str,
    request: Request,
    offset: Offset = 0,
    limit: Limit = 100,
) -> AnalyticsResponse:

    with archive_access():
        repository = get_repository(request)

        record = repository.statistics(
            id,
            offset=offset,
            limit=limit,
        )

        return AnalyticsResponse(
            experiment_id=id,
            available=True,
            reason=None,
            data=dataset_response(record),
        )




@router.get(
    "/{id}/charts",
    response_model=ChartCatalog,
    summary="List archived research charts",
    description=(
        "Returns the registered scientific charts "
        "with verified SHA-256 checksums, original "
        "file sizes and relative resource URLs."
    ),
)
def charts(
    id: str,
    request: Request,
) -> ChartCatalog:

    with archive_access():
        repository = get_repository(request)
        definition = repository.experiment(id)

        items = []

        for name in repository.charts(id):

            data, digest = repository.chart(
                id,
                name,
            )

            items.append(
                ChartInfo(
                    name=name,
                    source=definition.chart_path(name),
                    sha256=digest,
                    size_bytes=len(data),
                    media_type="image/png",
                    url=(
                        f"/api/v1/experiments/"
                        f"{id}/charts/{name}"
                    ),
                )
            )

        return ChartCatalog(
            experiment_id=id,
            count=len(items),
            charts=items,
        )


@router.get(
    "/{id}/charts/{name}",
    response_class=Response,
    response_model=None,
    summary="Read an archived research chart",
    description=(
        "Returns the original verified PNG bytes. "
        "No chart regeneration, resizing or "
        "recompression is performed."
    ),
    responses={
        200: {
            "description": "Original research PNG",
            "content": {
                "image/png": {
                    "schema": {
                        "type": "string",
                        "format": "binary",
                    }
                }
            },
            "headers": {
                "ETag": {
                    "description": (
                        "Quoted SHA-256 of the PNG bytes"
                    ),
                    "schema": {"type": "string"},
                },
                "X-Content-Type-Options": {
                    "schema": {
                        "type": "string",
                        "enum": ["nosniff"],
                    }
                },
                "Cache-Control": {
                    "schema": {"type": "string"}
                },
            },
        },
    },
)
def chart(
    id: str,
    name: str,
    request: Request,
) -> Response:

    with archive_access():
        repository = get_repository(request)

        data, digest = repository.chart(
            id,
            name,
        )

        return Response(
            content=data,
            media_type="image/png",
            headers={
                "ETag": f'"{digest}"',
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "no-cache",
            },
        )
