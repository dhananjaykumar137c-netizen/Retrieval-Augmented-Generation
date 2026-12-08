"""Embedded Qdrant vector store implementation."""

import logging
import uuid

from qdrant_client import QdrantClient, models

from backend.config import (
    EMBED_DIM,
    QDRANT_COLLECTION,
    QDRANT_PATH,
    UPSERT_BATCH_SIZE,
)
from backend.exceptions import RAGEngineError, classify_error
from backend.retrieval.vector_store import BaseVectorStore, SearchMatch

logger = logging.getLogger(__name__)


class QdrantVectorStore(BaseVectorStore):
    """Local embedded Qdrant implementation of :class:`BaseVectorStore`."""

    def __init__(
        self,
        path: str = QDRANT_PATH,
        collection_name: str = QDRANT_COLLECTION,
        embed_dim: int = EMBED_DIM,
    ):
        logger.info(
            "Opening embedded Qdrant store at path=%s, collection=%s …",
            path,
            collection_name,
        )
        self.path = path
        self.collection_name = collection_name
        self.embed_dim = embed_dim
        self.client = QdrantClient(path=path)

        if not self.client.collection_exists(collection_name=self.collection_name):
            logger.info(
                "Creating Qdrant collection=%s (dim=%d, distance=COSINE) …",
                self.collection_name,
                self.embed_dim,
            )
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.embed_dim,
                    distance=models.Distance.COSINE,
                ),
            )

    @staticmethod
    def _pdf_filter(pdf_hash: str) -> models.Filter:
        """Build a Qdrant payload filter matching *pdf_hash*."""
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="pdf_hash",
                    match=models.MatchValue(value=pdf_hash),
                )
            ]
        )

    @staticmethod
    def _to_point_id(raw_id: str) -> str:
        """Convert an arbitrary string ID into a deterministic UUIDv5 string."""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, raw_id))

    def check_embeddings_exist(self, pdf_hash: str) -> bool:
        """Return ``True`` if Qdrant already contains points for *pdf_hash*."""
        try:
            points, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=self._pdf_filter(pdf_hash),
                limit=1,
                with_payload=False,
                with_vectors=False,
            )
            return len(points) > 0
        except Exception as exc:
            try:
                classify_error(exc)
            except RAGEngineError:
                raise
            except Exception:
                pass

            logger.exception(
                "Failed to check Qdrant embeddings for pdf_hash=%s",
                pdf_hash,
            )
            return False

    def upsert_vectors(
        self,
        vectors: list[dict],
        *,
        batch_size: int = UPSERT_BATCH_SIZE,
    ) -> None:
        """Upsert *vectors* into Qdrant in batches."""
        if not vectors:
            return

        logger.info("Upserting %d vectors into Qdrant …", len(vectors))
        total_batches = (len(vectors) - 1) // batch_size + 1

        for i in range(0, len(vectors), batch_size):
            batch = vectors[i : i + batch_size]
            points: list[models.PointStruct] = []
            for vec in batch:
                raw_id = str(vec["id"])
                metadata = vec.get("metadata", {})
                payload = {
                    "original_id": raw_id,
                    "text": metadata.get("text", ""),
                    "page": metadata.get("page", 0),
                    "pdf_hash": metadata.get("pdf_hash", ""),
                }
                if "chunk_id" in metadata:
                    payload["chunk_id"] = metadata["chunk_id"]

                points.append(
                    models.PointStruct(
                        id=self._to_point_id(raw_id),
                        vector=vec["values"],
                        payload=payload,
                    )
                )

            try:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                )
            except Exception as exc:
                classify_error(exc)

            logger.info("Uploaded batch %d/%d", i // batch_size + 1, total_batches)

        logger.info("Stored %d embeddings in Qdrant", len(vectors))

    def query(
        self,
        vector: list[float],
        *,
        pdf_hash: str,
        top_k: int = 5,
    ) -> list[SearchMatch]:
        """Query Qdrant for the top-k matching chunks filtered by *pdf_hash*."""
        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=vector,
                query_filter=self._pdf_filter(pdf_hash),
                limit=top_k,
                with_payload=True,
            )
        except Exception as exc:
            classify_error(exc)

        matches: list[SearchMatch] = []
        for point in response.points:
            payload = point.payload or {}
            raw_chunk_id = payload.get("chunk_id")
            matches.append(
                SearchMatch(
                    id=str(payload.get("original_id", point.id)),
                    score=float(point.score),
                    text=str(payload.get("text", "")),
                    page=int(payload.get("page", 0)),
                    pdf_hash=str(payload.get("pdf_hash", pdf_hash)),
                    chunk_id=int(raw_chunk_id) if raw_chunk_id is not None else None,
                )
            )
        return matches

    def delete_document(self, pdf_hash: str) -> None:
        """Delete all Qdrant points associated with *pdf_hash*."""
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=self._pdf_filter(pdf_hash),
                ),
            )
        except Exception as exc:
            classify_error(exc)

    def close(self) -> None:
        """Close the embedded Qdrant client to release the local file lock."""
        if self.client is not None:
            self.client.close()

    def __enter__(self) -> "QdrantVectorStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
