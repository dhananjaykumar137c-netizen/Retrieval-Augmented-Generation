"""Pinecone vector store client, index operations, upsert, and search."""

import logging

from pinecone import Pinecone

from backend.config import (
    EMBED_DIM,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    UPSERT_BATCH_SIZE,
)
from backend.exceptions import RAGEngineError, classify_error

logger = logging.getLogger(__name__)


class VectorStore:
    """Wrapper around Pinecone client and index operations."""

    def __init__(
        self,
        api_key: str | None = PINECONE_API_KEY,
        index_name: str = PINECONE_INDEX_NAME,
    ):
        logger.info("Connecting to Pinecone index=%s …", index_name)
        self.client = Pinecone(api_key=api_key)
        self.index = self.client.Index(index_name)

    def check_embeddings_exist(self, pdf_hash: str) -> bool:
        """Check whether Pinecone already contains vectors for *pdf_hash*.

        Raises :class:`RAGEngineError` sub-classes for fatal conditions.
        Non-fatal Pinecone errors are logged and return ``False``.
        """
        try:
            dummy_vector = [0.0] * EMBED_DIM
            results = self.index.query(
                vector=dummy_vector,
                filter={"pdf_hash": pdf_hash},
                top_k=1,
            )
            return len(results.matches) > 0
        except Exception as exc:
            try:
                classify_error(exc)
            except RAGEngineError:
                raise
            except Exception:
                pass

            logger.exception(
                "Failed to check embeddings for pdf_hash=%s – "
                "possible transient Pinecone error",
                pdf_hash,
            )
            return False

    def upsert_vectors(
        self,
        vectors: list[dict],
        *,
        batch_size: int = UPSERT_BATCH_SIZE,
    ) -> None:
        """Upsert *vectors* into Pinecone in batches."""
        if not vectors:
            return

        logger.info("Uploading %d vectors to Pinecone …", len(vectors))
        total_batches = (len(vectors) - 1) // batch_size + 1
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i : i + batch_size]
            try:
                self.index.upsert(vectors=batch)
            except Exception as exc:
                classify_error(exc)
            logger.info("Uploaded batch %d/%d", i // batch_size + 1, total_batches)

        logger.info("Stored %d embeddings", len(vectors))

    def query(
        self,
        vector: list[float],
        *,
        pdf_hash: str,
        top_k: int = 5,
    ):
        """Query Pinecone for the top-k matching chunks filtered by *pdf_hash*."""
        try:
            return self.index.query(
                vector=vector,
                top_k=top_k,
                include_metadata=True,
                filter={"pdf_hash": pdf_hash},
            )
        except Exception as exc:
            classify_error(exc)
