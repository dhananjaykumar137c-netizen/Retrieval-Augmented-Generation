"""Vector store abstraction and Pinecone implementation."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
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


@dataclass(frozen=True)
class SearchMatch:
    """Normalized vector search result returned by all vector store backends."""

    id: str
    score: float
    text: str
    page: int
    pdf_hash: str
    chunk_id: int | None = None


class BaseVectorStore(ABC):
    """Abstract interface for vector database backends."""

    @abstractmethod
    def check_embeddings_exist(self, pdf_hash: str) -> bool:
        """Return ``True`` if vectors already exist for *pdf_hash*."""

    @abstractmethod
    def upsert_vectors(
        self,
        vectors: list[dict],
        *,
        batch_size: int = 100,
    ) -> None:
        """Upsert *vectors* into the vector store in batches."""

    @abstractmethod
    def query(
        self,
        vector: list[float],
        *,
        pdf_hash: str,
        top_k: int = 5,
    ) -> list[SearchMatch]:
        """Query for the top-k matching chunks filtered by *pdf_hash*."""

    @abstractmethod
    def delete_document(self, pdf_hash: str) -> None:
        """Delete all vectors associated with *pdf_hash*."""


class PineconeVectorStore(BaseVectorStore):
    """Pinecone implementation of :class:`BaseVectorStore`."""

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
    ) -> list[SearchMatch]:
        """Query Pinecone for the top-k matching chunks filtered by *pdf_hash*."""
        try:
            results = self.index.query(
                vector=vector,
                top_k=top_k,
                include_metadata=True,
                filter={"pdf_hash": pdf_hash},
            )
        except Exception as exc:
            classify_error(exc)

        matches: list[SearchMatch] = []
        for match in getattr(results, "matches", []) or []:
            metadata = getattr(match, "metadata", None) or {}
            raw_chunk_id = metadata.get("chunk_id")
            matches.append(
                SearchMatch(
                    id=str(match.id),
                    score=float(match.score),
                    text=str(metadata.get("text", "")),
                    page=int(metadata.get("page", 0)),
                    pdf_hash=str(metadata.get("pdf_hash", pdf_hash)),
                    chunk_id=int(raw_chunk_id) if raw_chunk_id is not None else None,
                )
            )
        return matches

    def delete_document(self, pdf_hash: str) -> None:
        """Delete all Pinecone vectors associated with *pdf_hash*."""
        try:
            self.index.delete(filter={"pdf_hash": pdf_hash})
        except Exception as exc:
            classify_error(exc)


# Backwards-compatible alias
VectorStore = PineconeVectorStore
