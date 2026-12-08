"""Chat and session reset routes."""

from fastapi import APIRouter, Request

from backend.api.routes import validation_error
from backend.schemas import ChatRequest, ChatResponse, ResetResponse

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(request: Request, req: ChatRequest):
    """Ask a question against a previously uploaded PDF."""
    if not req.question.strip():
        return validation_error("Question cannot be empty.")

    rag_service = request.app.state.rag_service
    result = rag_service.query(
        req.question,
        req.pdf_hash,
        top_k=req.top_k,
    )
    return ChatResponse(answer=result["answer"], sources=result["sources"])


@router.post("/reset", response_model=ResetResponse)
def reset() -> ResetResponse:
    """Acknowledge a session/chat reset from the frontend."""
    return ResetResponse(status="ok", message="Session reset acknowledged.")
