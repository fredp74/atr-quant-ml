"""System health and version endpoints."""

from fastapi import APIRouter, Request

from atr_quant_ml.api.schemas import (
    HealthResponse,
    VersionResponse,
)

router = APIRouter(tags=["System"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health",
)
def health(request: Request) -> HealthResponse:
    """Return service liveness information."""

    settings = request.app.state.settings

    return HealthResponse(
        status="ok",
        service=settings.title,
        read_only=True,
    )


@router.get(
    "/api/v1/version",
    response_model=VersionResponse,
    summary="API version",
)
def version(request: Request) -> VersionResponse:
    """Return API and research package identification."""

    settings = request.app.state.settings

    return VersionResponse(
        api_version=settings.api_version,
        package_version=settings.package_version,
        build=settings.build,
        organization=settings.organization,
        research_only=True,
    )
