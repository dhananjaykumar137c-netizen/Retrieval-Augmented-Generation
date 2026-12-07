"""Offline FastAPI endpoint tests verifying upload, chat SourceItem payloads, and reset."""

from backend.exceptions import BillingOrQuotaError


def test_health(client):
    """GET /api/health returns 200 OK."""
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_upload_rejects_non_pdf(client):
    """POST /api/upload rejects non-PDF files with HTTP 400."""
    res = client.post(
        "/api/upload",
        files={"file": ("notes.txt", b"plain text", "text/plain")},
    )
    assert res.status_code == 400
    data = res.json()
    assert data["error"] is True


def test_upload_and_chat_returns_source_items(client, sample_pdf_bytes):
    """POST /api/upload followed by POST /api/chat returns structured SourceItem citations."""
    upload_res = client.post(
        "/api/upload",
        files={"file": ("sample.pdf", sample_pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 200
    upload_data = upload_res.json()
    assert upload_data["status"] == "ready"
    assert upload_data["cached"] is False
    pdf_hash = upload_data["pdf_hash"]

    chat_res = client.post(
        "/api/chat",
        json={"pdf_hash": pdf_hash, "question": "What does virtual memory map?", "top_k": 5},
    )
    assert chat_res.status_code == 200
    chat_data = chat_res.json()
    assert isinstance(chat_data["answer"], str)
    assert len(chat_data["answer"]) > 0
    assert isinstance(chat_data["sources"], list)
    assert len(chat_data["sources"]) >= 1

    for src in chat_data["sources"]:
        assert isinstance(src, dict)
        assert isinstance(src["page"], int)
        assert isinstance(src["score"], float)
        assert isinstance(src["text"], str) and len(src["text"]) > 0
        assert src["chunk_id"] is None or isinstance(src["chunk_id"], int)
        # Score is rounded to at most 4 decimal places
        assert round(src["score"], 4) == src["score"]


def test_chat_empty_question_returns_400(client):
    """POST /api/chat with whitespace-only question returns HTTP 400."""
    res = client.post(
        "/api/chat",
        json={"pdf_hash": "nonexistent", "question": "   ", "top_k": 5},
    )
    assert res.status_code == 400
    assert res.json()["error"] is True


def test_chat_no_matches_returns_empty_sources(client):
    """POST /api/chat for an unindexed pdf_hash returns empty SourceItem list."""
    res = client.post(
        "/api/chat",
        json={"pdf_hash": "missing-hash", "question": "Anything?", "top_k": 5},
    )
    assert res.status_code == 200
    assert res.json() == {
        "answer": "No relevant information found.",
        "sources": [],
    }


def test_chat_fatal_engine_error_returns_402(client, sample_pdf_bytes, mock_llm):
    """Fatal LLM errors propagate as structured ErrorResponse with fatal_session_end=True."""
    upload_res = client.post(
        "/api/upload",
        files={"file": ("sample.pdf", sample_pdf_bytes, "application/pdf")},
    )
    pdf_hash = upload_res.json()["pdf_hash"]

    mock_llm.error_to_raise = BillingOrQuotaError("Quota exceeded")
    res = client.post(
        "/api/chat",
        json={"pdf_hash": pdf_hash, "question": "CPU scheduling?", "top_k": 3},
    )
    assert res.status_code == 402
    data = res.json()
    assert data["error"] is True
    assert data["fatal_session_end"] is True


def test_reset_endpoint(client):
    """POST /api/reset returns 200 OK."""
    res = client.post("/api/reset")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
