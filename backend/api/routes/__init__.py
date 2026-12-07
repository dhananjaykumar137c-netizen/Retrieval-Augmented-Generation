"""API route modules and shared HTTP response helpers."""

from fastapi.responses import JSONResponse

from backend.schemas import ErrorResponse


def validation_error(message: str) -> JSONResponse:
    """Return a 400 response that keeps the chat session alive."""
    return JSONResponse(
        status_code=400,
        content=ErrorResponse(
            fatal_session_end=False,
            error_code="VALIDATION_ERROR",
            message=message,
        ).model_dump(),
    )
