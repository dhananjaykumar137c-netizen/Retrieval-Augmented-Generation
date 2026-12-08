"""Pydantic request and response schemas for the RAG API."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    pdf_hash: str
    question: str
    top_k: int = Field(default=5, ge=1, le=20)


class SourceItem(BaseModel):
    page: int
    score: float
    text: str
    chunk_id: int | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceItem]


class UploadResponse(BaseModel):
    status: str
    pdf_hash: str
    filename: str
    cached: bool


class ResetResponse(BaseModel):
    status: str
    message: str


class HealthResponse(BaseModel):
    status: str


class ErrorResponse(BaseModel):
    """Standardised error payload."""

    error: bool = True
    fatal_session_end: bool
    error_code: str
    message: str
