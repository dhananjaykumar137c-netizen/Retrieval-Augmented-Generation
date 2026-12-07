"""Offline unit tests for error classification and MockLLM failure simulation."""

import pytest

from backend.exceptions import (
    AuthFailedError,
    BillingOrQuotaError,
    EngineOfflineError,
    classify_error,
)


class _FakeHTTPError(Exception):
    """Minimal exception carrying an HTTP status attribute."""

    def __init__(self, status_code: int, message: str = "HTTP error"):
        super().__init__(message)
        self.status_code = status_code


@pytest.mark.parametrize("status_code", [402, 429])
def test_classify_error_billing_or_quota(status_code: int):
    """HTTP 402 and 429 map to BillingOrQuotaError."""
    exc = _FakeHTTPError(status_code, f"status {status_code}")
    with pytest.raises(BillingOrQuotaError) as exc_info:
        classify_error(exc)
    assert exc_info.value.error_code == "BILLING_OR_QUOTA"


@pytest.mark.parametrize("status_code", [401, 403])
def test_classify_error_auth_failed(status_code: int):
    """HTTP 401 and 403 map to AuthFailedError."""
    exc = _FakeHTTPError(status_code, f"status {status_code}")
    with pytest.raises(AuthFailedError) as exc_info:
        classify_error(exc)
    assert exc_info.value.error_code == "AUTH_FAILED"


def test_classify_error_connection_error():
    """ConnectionError maps to EngineOfflineError."""
    exc = ConnectionError("Service unreachable")
    with pytest.raises(EngineOfflineError) as exc_info:
        classify_error(exc)
    assert exc_info.value.error_code == "ENGINE_OFFLINE"


@pytest.mark.parametrize(
    "exc, expected_type",
    [
        (_FakeHTTPError(402), BillingOrQuotaError),
        (_FakeHTTPError(429), BillingOrQuotaError),
        (_FakeHTTPError(401), AuthFailedError),
        (_FakeHTTPError(403), AuthFailedError),
        (ConnectionError("offline"), EngineOfflineError),
    ],
)
def test_mock_llm_error_to_raise_maps_via_classify_error(mock_llm, exc, expected_type):
    """MockLLM routes error_to_raise through classify_error."""
    mock_llm.error_to_raise = exc
    with pytest.raises(expected_type):
        mock_llm("Test prompt")
