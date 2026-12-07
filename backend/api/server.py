"""FastAPI application factory, CORS, static mounts, lifespan, and error handling."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.api.routes import chat, documents, health
from backend.config import FRONTEND_DIR
from backend.exceptions import RAGEngineError
from backend.schemas import ErrorResponse
from backend.services.rag_service import RAGService

logger = logging.getLogger(__name__)

_ERROR_CODE_TO_HTTP = {
    "BILLING_OR_QUOTA": 402,
    "AUTH_FAILED": 403,
    "ENGINE_OFFLINE": 503,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise heavy resources exactly once at server startup."""
    logger.info("Starting up – loading embedding model & Pinecone index …")
    app.state.rag_service = RAGService.from_config()
    logger.info("Startup complete.")
    yield
    logger.info("Shutting down.")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="RAG API",
        description="Upload a PDF, ask questions, get AI-powered answers.",
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(RAGEngineError)
    def handle_rag_engine_error(_request: Request, exc: RAGEngineError):
        http_status = _ERROR_CODE_TO_HTTP.get(exc.error_code, 500)
        logger.error(
            "Fatal RAG error [%s]: %s (original=%s)",
            exc.error_code,
            exc,
            exc.original,
        )
        return JSONResponse(
            status_code=http_status,
            content=ErrorResponse(
                fatal_session_end=True,
                error_code=exc.error_code,
                message=str(exc),
            ).model_dump(),
        )

    application.include_router(health.router)
    application.include_router(documents.router)
    application.include_router(chat.router)

    if FRONTEND_DIR.exists():
        application.mount(
            "/static",
            StaticFiles(directory=str(FRONTEND_DIR)),
            name="static",
        )

        @application.get("/", include_in_schema=False)
        def serve_frontend():
            return FileResponse(str(FRONTEND_DIR / "index.html"))

    return application


app = create_app()
