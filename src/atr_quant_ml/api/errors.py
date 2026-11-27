"""Controlled research API errors."""

from fastapi import Request
from fastapi.responses import JSONResponse

from atr_quant_ml.api.schemas import ErrorResponse


class ResearchAPIError(Exception):

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


async def research_error_handler(
    request: Request,
    exc: ResearchAPIError,
) -> JSONResponse:

    response = ErrorResponse(
        code=exc.code,
        message=exc.message,
    )

    return JSONResponse(
        status_code=exc.status_code,
        content=response.model_dump(mode="json"),
    )


async def internal_error_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Return a sanitized internal server error."""

    response = ErrorResponse(
        code="internal_error",
        message="An internal server error occurred.",
    )

    return JSONResponse(
        status_code=500,
        content=response.model_dump(mode="json"),
        headers={
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store",
        },
    )
