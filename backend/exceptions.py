"""Custom exceptions and error classification for fatal RAG conditions."""


class RAGEngineError(Exception):
    """Base for fatal RAG errors that terminate a chat session."""

    error_code: str = "UNKNOWN"

    def __init__(self, message: str, *, original: Exception | None = None):
        super().__init__(message)
        self.original = original


class BillingOrQuotaError(RAGEngineError):
    """HTTP 402 / 429, quota exhaustion, billing issues, rate limits."""

    error_code = "BILLING_OR_QUOTA"


class AuthFailedError(RAGEngineError):
    """HTTP 401 / 403 – invalid or expired API key."""

    error_code = "AUTH_FAILED"


class EngineOfflineError(RAGEngineError):
    """LLM or vector-DB engine is unreachable or returned a server error."""

    error_code = "ENGINE_OFFLINE"


_BILLING_KEYWORDS = (
    "quota",
    "billing",
    "credit",
    "cost",
    "rate limit",
    "rate_limit",
    "insufficient_quota",
)


def classify_error(exc: Exception) -> None:
    """Inspect *exc* and raise a typed :class:`RAGEngineError` if it
    represents a fatal session-ending condition.

    If the error is **not** recognised as fatal it is re-raised as-is so
    callers can still handle it.
    """
    msg = str(exc).lower()
    status = getattr(exc, "status", None) or getattr(exc, "status_code", None)

    if status in (402, 429):
        raise BillingOrQuotaError(
            f"Service quota or billing limit reached (HTTP {status}).",
            original=exc,
        ) from exc

    if any(kw in msg for kw in _BILLING_KEYWORDS):
        raise BillingOrQuotaError(
            f"Billing / quota issue detected: {exc}",
            original=exc,
        ) from exc

    if status in (401, 403):
        raise AuthFailedError(
            f"Authentication failed (HTTP {status}). Check your API key.",
            original=exc,
        ) from exc

    if isinstance(exc, (ConnectionError, OSError)):
        raise EngineOfflineError(
            f"Cannot reach service: {exc}",
            original=exc,
        ) from exc

    if type(exc).__name__ == "ResponseError":
        raise EngineOfflineError(
            f"LLM engine error: {exc}",
            original=exc,
        ) from exc

    raise exc
