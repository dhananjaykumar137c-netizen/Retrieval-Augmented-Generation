"""Hybrid retrieval combining BM25 lexical search and Reciprocal Rank Fusion."""

from __future__ import annotations

from dataclasses import replace
import logging
from pathlib import Path
import pickle
import re
from typing import Any

from rank_bm25 import BM25Okapi

from backend.config import BM25_DIR
from backend.retrieval.vector_store import SearchMatch

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9_-]+")


def tokenize(text: str) -> list[str]:
    """Tokenize *text* into lowercase alphanumeric/hyphen/underscore tokens.

    Preserves technical identifiers, error codes, hex values, and acronyms
    such as ``SIGSEGV``, ``0x004F``, or ``HTTP-404``.
    """
    return _TOKEN_RE.findall(text.lower())


class BM25Store:
    """Per-document BM25Okapi index with disk persistence and in-memory cache."""

    def __init__(self, bm25_dir: str | Path = BM25_DIR):
        self.bm25_dir = Path(bm25_dir)
        self._cache: dict[str, tuple[BM25Okapi, list[dict[str, Any]]]] = {}

    def _index_path(self, pdf_hash: str) -> Path:
        return self.bm25_dir / f"{pdf_hash}.pkl"

    def build_and_save(self, pdf_hash: str, chunks: list[dict[str, Any]]) -> None:
        """Build a BM25 index from *chunks*, cache it, and persist to disk."""
        if not chunks:
            return

        tokenized_corpus = [tokenize(str(c.get("text", ""))) for c in chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        self._cache[pdf_hash] = (bm25, chunks)

        self.bm25_dir.mkdir(parents=True, exist_ok=True)
        path = self._index_path(pdf_hash)
        with path.open("wb") as fh:
            pickle.dump((bm25, chunks), fh)
        logger.info("Saved BM25 index (%d chunks) to %s", len(chunks), path)

    def load(self, pdf_hash: str) -> tuple[BM25Okapi, list[dict[str, Any]]] | None:
        """Load the BM25 index for *pdf_hash* from memory or disk, or ``None``."""
        if pdf_hash in self._cache:
            return self._cache[pdf_hash]

        path = self._index_path(pdf_hash)
        if not path.is_file():
            return None

        try:
            with path.open("rb") as fh:
                bm25, chunks = pickle.load(fh)
        except Exception:
            logger.exception("Failed to load BM25 index from %s", path)
            return None

        self._cache[pdf_hash] = (bm25, chunks)
        return bm25, chunks

    def query(
        self,
        query_text: str,
        *,
        pdf_hash: str,
        top_k: int = 15,
    ) -> list[SearchMatch]:
        """Return top-*top_k* BM25 matches for *query_text* within *pdf_hash*."""
        loaded = self.load(pdf_hash)
        if loaded is None:
            return []

        tokens = tokenize(query_text)
        if not tokens:
            return []

        bm25, chunks = loaded
        scores = bm25.get_scores(tokens)

        ranked = sorted(
            ((i, float(score)) for i, score in enumerate(scores) if score > 0.0),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]

        matches: list[SearchMatch] = []
        for idx, score in ranked:
            chunk = chunks[idx]
            raw_chunk_id = chunk.get("chunk_id")
            matches.append(
                SearchMatch(
                    id=str(chunk.get("id", f"{pdf_hash}_{idx}")),
                    score=score,
                    text=str(chunk.get("text", "")),
                    page=int(chunk.get("page", 0)),
                    pdf_hash=str(chunk.get("pdf_hash", pdf_hash)),
                    chunk_id=int(raw_chunk_id) if raw_chunk_id is not None else None,
                )
            )
        return matches

    def delete_document(self, pdf_hash: str) -> None:
        """Remove *pdf_hash* from the in-memory cache and delete its ``.pkl`` file."""
        self._cache.pop(pdf_hash, None)
        path = self._index_path(pdf_hash)
        if path.exists():
            path.unlink()
            logger.info("Deleted BM25 index %s", path)


def reciprocal_rank_fusion(
    dense_matches: list[SearchMatch],
    bm25_matches: list[SearchMatch],
    k: int = 60,
    top_n: int = 15,
) -> list[SearchMatch]:
    """Merge dense and BM25 match lists using Reciprocal Rank Fusion (RRF).

    Deduplicates chunks by ``match.id`` (falling back to ``(match.page, match.text)``),
    computes ``sum(1 / (k + rank))``, and returns the top-*top_n* fused
    :class:`SearchMatch` objects sorted by RRF score descending.
    """
    rrf_scores: dict[str | tuple[int, str], float] = {}
    representatives: dict[str | tuple[int, str], SearchMatch] = {}

    for match_list in (dense_matches, bm25_matches):
        for rank, match in enumerate(match_list, start=1):
            key: str | tuple[int, str] = (
                match.id if match.id else (match.page, match.text)
            )
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank)
            if key not in representatives or (
                representatives[key].chunk_id is None and match.chunk_id is not None
            ):
                representatives[key] = match

    sorted_keys = sorted(rrf_scores, key=lambda key: rrf_scores[key], reverse=True)[
        :top_n
    ]
    return [replace(representatives[key], score=rrf_scores[key]) for key in sorted_keys]
