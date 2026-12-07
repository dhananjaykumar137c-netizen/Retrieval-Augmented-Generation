"""Ingestion pipeline orchestrating load -> chunk -> embed -> upsert."""

import logging

from backend.config import ENCODE_BATCH_SIZE
from backend.ingestion.chunker import split_documents
from backend.ingestion.loader import load_pdf
from backend.retrieval.embeddings import Embedder
from backend.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


def ingest_pdf(
    file_path: str,
    pdf_hash: str,
    *,
    embedder: Embedder,
    vector_store: VectorStore,
) -> int:
    """Load, chunk, embed, and upsert a PDF into the vector store.

    Returns the number of vectors stored.
    """
    docs = load_pdf(file_path)
    chunks = split_documents(docs)

    logger.info("Creating embeddings (batch_size=%d) …", ENCODE_BATCH_SIZE)
    texts = [chunk.page_content for chunk in chunks]
    all_embeddings = embedder.encode_batch(texts, batch_size=ENCODE_BATCH_SIZE)

    vectors = [
        {
            "id": f"{pdf_hash}_{i}",
            "values": embedding.tolist(),
            "metadata": {
                "text": chunk.page_content,
                "pdf_hash": pdf_hash,
                "chunk_id": i,
                "page": chunk.metadata.get("page", 0),
            },
        }
        for i, (chunk, embedding) in enumerate(zip(chunks, all_embeddings))
    ]

    vector_store.upsert_vectors(vectors)
    return len(vectors)
