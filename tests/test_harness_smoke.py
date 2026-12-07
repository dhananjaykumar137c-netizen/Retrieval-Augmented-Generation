"""Minimal offline smoke test verifying FastAPI test harness wiring."""


def test_health_endpoint_offline(client):
    """GET /api/health returns 200 OK using the offline mocked TestClient."""
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
