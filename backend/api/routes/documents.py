"""Document upload and indexing routes."""

import logging
import os
import tempfile

from fastapi import APIRouter, File, Request, UploadFile

from backend.api.routes import validation_error
from backend.schemas import UploadResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["documents"])


@router.post("/upload", response_model=UploadResponse)
def upload_pdf(request: Request, file: UploadFile = File(...)):
    """Upload a PDF, compute its hash, and ingest into Pinecone if new."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return validation_error("Only .pdf files are accepted.")

    content = file.file.read()
    if len(content) == 0:
        return validation_error("Uploaded file is empty.")

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        rag_service = request.app.state.rag_service
        pdf_hash, cached = rag_service.ensure_indexed(tmp_path)

        return UploadResponse(
            status="ready",
            pdf_hash=pdf_hash,
            filename=file.filename,
            cached=cached,
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
            logger.debug("Cleaned up temp file %s", tmp_path)
