"""FastAPI application factory for ATR Quant ML."""

from fastapi import FastAPI, Request

from atr_quant_ml.api.settings import APISettings
from atr_quant_ml.api.routers.system import router as system_router
from atr_quant_ml.api.routers.experiments import router as experiments_router
from atr_quant_ml.api.errors import (
    ResearchAPIError,
    research_error_handler,
    internal_error_handler,
)


DESCRIPTION = """
ATR Quant ML is a quantitative research integration API.

The service provides read-only access to archived
scientific research results.

Research results are historical and do not establish
future profitability.

EXP007 is a reserved historical holdout evaluation,
not prospective validation.

No live trading, order execution, model retraining,
or market data downloading is provided.
"""


def create_app(
    settings: APISettings | None = None,
) -> FastAPI:
    """Create an independent research API application."""

    configuration = (
        settings if settings is not None
        else APISettings()
    )

    app = FastAPI(
        title=configuration.title,
        version=configuration.api_version,
        description=DESCRIPTION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        contact={
            "name": configuration.organization,
            "url": "https://algotradingresearch.com",
        },
        debug=False,
    )

    app.state.settings = configuration
    app.include_router(system_router)
    app.include_router(experiments_router)
    app.add_exception_handler(
        ResearchAPIError,
        research_error_handler,
    )

    app.add_exception_handler(
        Exception,
        internal_error_handler,
    )

    @app.middleware("http")
    async def security_headers(
        request: Request,
        call_next,
    ):
        response = await call_next(request)

        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"

        if "Cache-Control" not in response.headers:
            response.headers["Cache-Control"] = "no-store"

        return response

    return app
