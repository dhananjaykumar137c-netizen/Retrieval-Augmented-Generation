"""Thin orchestrator combining ingestion, retrieval, and generation."""

import logging

from backend.generation.llm import generate_answer
from backend.generation.prompts import build_rag_prompt
from backend.ingestion.loader import get_pdf_hash
from backend.ingestion.pipeline import ingest_pdf
from backend.retrieval.embeddings import Embedder
from backend.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


class RAGService:
    """Coordinates PDF ingestion and RAG question answering."""

    def __init__(self, embedder: Embedder, vector_store: VectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

    @classmethod
    def from_config(cls) -> "RAGService":
        """Initialize shared Embedder and VectorStore from configuration."""
        logger.info("Initialising RAG resources …")
        embedder = Embedder()
        vector_store = VectorStore()
        logger.info("RAG resources ready.")
        return cls(embedder=embedder, vector_store=vector_store)

    def ensure_indexed(self, file_path: str) -> tuple[str, bool]:
        """Compute hash for *file_path* and ingest if not already cached.

        Returns ``(pdf_hash, cached)``.
        """
        pdf_hash = get_pdf_hash(file_path)
        if self.vector_store.check_embeddings_exist(pdf_hash):
            logger.info("PDF %s already embedded – returning cached.", pdf_hash)
            return pdf_hash, True

        logger.info("Ingesting new PDF (%s) …", pdf_hash)
        ingest_pdf(
            file_path,
            pdf_hash,
            embedder=self.embedder,
            vector_store=self.vector_store,
        )
        return pdf_hash, False

    def query(
        self,
        question: str,
        pdf_hash: str,
        *,
        top_k: int = 5,
        model: str | None = None,
    ) -> dict:
        """Retrieve relevant chunks for *question* and generate an answer."""
        logger.info("Question: %s", question)

        question_embedding = self.embedder.encode_query(question)
        results = self.vector_store.query(
            question_embedding.tolist(),
            pdf_hash=pdf_hash,
            top_k=top_k,
        )

        if not results or not results.matches:
            return {"answer": "No relevant information found.", "pages": []}

        context_parts: list[str] = []
        pages_seen: set[int] = set()

        for match in results.matches:
            context_parts.append(match.metadata["text"])
            pages_seen.add(match.metadata.get("page", 0))

        context = "\n\n".join(context_parts)
        source_pages = sorted(pages_seen)

        prompt = build_rag_prompt(context, question)
        answer = generate_answer(prompt, model=model)
        logger.info("Answer: %s", answer)

        return {"answer": answer, "pages": source_pages}
