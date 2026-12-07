"""Embedding model initialization and encoding wrapper."""

import logging

from sentence_transformers import SentenceTransformer

from backend.config import EMBED_MODEL, ENCODE_BATCH_SIZE

logger = logging.getLogger(__name__)


class Embedder:
    """Thin wrapper around SentenceTransformer for query and batch encoding."""

    def __init__(self, model_name: str = EMBED_MODEL):
        logger.info("Loading embedding model: %s …", model_name)
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode_query(self, text: str):
        """Encode a single query string into an embedding vector."""
        return self._model.encode(text)

    def encode_batch(
        self,
        texts: list[str],
        *,
        batch_size: int = ENCODE_BATCH_SIZE,
        show_progress_bar: bool = True,
    ):
        """Encode a list of texts in batches."""
        return self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )
