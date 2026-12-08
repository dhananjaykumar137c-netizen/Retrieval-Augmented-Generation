"""Cross-encoder reranking for second-stage retrieval refinement."""

from abc import ABC, abstractmethod
from dataclasses import replace
import logging

from sentence_transformers import CrossEncoder

from backend.config import RERANKER_MODEL
from backend.retrieval.vector_store import SearchMatch

logger = logging.getLogger(__name__)


class BaseReranker(ABC):
    """Abstract interface for second-stage retrieval rerankers."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        matches: list[SearchMatch],
        top_k: int,
    ) -> list[SearchMatch]:
        """Re-score *matches* against *query* and return the top-*top_k* results."""


class CrossEncoderReranker(BaseReranker):
    """Local cross-encoder reranker powered by ``sentence_transformers.CrossEncoder``."""

    def __init__(self, model_name: str = RERANKER_MODEL):
        logger.info("Loading cross-encoder reranker model: %s …", model_name)
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        matches: list[SearchMatch],
        top_k: int,
    ) -> list[SearchMatch]:
        """Score ``(query, match.text)`` pairs and return top-*top_k* sorted descending."""
        if not matches or top_k <= 0:
            return []

        pairs = [(query, match.text) for match in matches]
        scores = self.model.predict(pairs)

        reranked = [
            replace(match, score=float(score))
            for match, score in zip(matches, scores)
        ]
        reranked.sort(key=lambda m: m.score, reverse=True)
        return reranked[:top_k]
