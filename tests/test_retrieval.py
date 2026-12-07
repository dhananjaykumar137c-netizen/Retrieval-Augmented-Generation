"""Offline unit tests for Phase 3 hybrid search (BM25 + RRF) and reranking."""

from backend.retrieval.hybrid import BM25Store, reciprocal_rank_fusion
from backend.retrieval.vector_store import SearchMatch
from backend.schemas import SourceItem


def test_bm25_store_exact_code_lookup_persist_reload_delete(tmp_path):
    """BM25Store ranks exact error codes #1, persists to .pkl, reloads, and deletes."""
    bm25_dir = tmp_path / "bm25"
    pdf_hash = "doc_err_codes"
    chunks = [
        {
            "id": f"{pdf_hash}_0",
            "text": "General overview of virtual memory and paging.",
            "page": 1,
            "pdf_hash": pdf_hash,
            "chunk_id": 0,
        },
        {
            "id": f"{pdf_hash}_1",
            "text": "Kernel panic triggered by ERR_404_PAGE_FAULT at address 0x004F.",
            "page": 4,
            "pdf_hash": pdf_hash,
            "chunk_id": 1,
        },
        {
            "id": f"{pdf_hash}_2",
            "text": "Process scheduler allocates CPU time slices to runnable threads.",
            "page": 7,
            "pdf_hash": pdf_hash,
            "chunk_id": 2,
        },
    ]

    store = BM25Store(bm25_dir=bm25_dir)
    store.build_and_save(pdf_hash, chunks)

    pkl_path = bm25_dir / f"{pdf_hash}.pkl"
    assert pkl_path.is_file()

    # Query exact error code
    hits = store.query("ERR_404_PAGE_FAULT", pdf_hash=pdf_hash, top_k=3)
    assert len(hits) >= 1
    assert hits[0].id == f"{pdf_hash}_1"
    assert hits[0].page == 4
    assert hits[0].chunk_id == 1

    # Reload from disk in a fresh BM25Store instance (cold in-memory cache)
    reloaded_store = BM25Store(bm25_dir=bm25_dir)
    reloaded_hits = reloaded_store.query("0x004F", pdf_hash=pdf_hash, top_k=3)
    assert len(reloaded_hits) >= 1
    assert reloaded_hits[0].id == f"{pdf_hash}_1"

    # Delete removes the .pkl file and clears results
    reloaded_store.delete_document(pdf_hash)
    assert not pkl_path.exists()
    assert reloaded_store.query("ERR_404_PAGE_FAULT", pdf_hash=pdf_hash, top_k=3) == []


def test_reciprocal_rank_fusion_merges_and_respects_top_n():
    """RRF boosts chunks appearing in both lists, deduplicates, and caps at top_n."""
    dense = [
        SearchMatch(id="c1", score=0.95, text="Only in dense", page=1, pdf_hash="h", chunk_id=1),
        SearchMatch(id="c_both", score=0.88, text="In both lists", page=2, pdf_hash="h", chunk_id=2),
        SearchMatch(id="c3", score=0.70, text="Dense third", page=3, pdf_hash="h", chunk_id=3),
    ]
    bm25 = [
        SearchMatch(id="c_both", score=12.4, text="In both lists", page=2, pdf_hash="h", chunk_id=2),
        SearchMatch(id="c4", score=8.1, text="Only in bm25", page=4, pdf_hash="h", chunk_id=4),
    ]

    fused = reciprocal_rank_fusion(dense, bm25, k=60, top_n=3)
    assert len(fused) == 3
    # c_both is rank 2 in dense + rank 1 in bm25 -> highest combined RRF score
    assert fused[0].id == "c_both"
    expected_both_score = (1.0 / (60 + 2)) + (1.0 / (60 + 1))
    assert abs(fused[0].score - expected_both_score) < 1e-9

    # No duplicate IDs
    ids = [m.id for m in fused]
    assert len(ids) == len(set(ids))


def test_rag_service_retrieval_fuses_and_reranks(
    mock_rag_service,
    mock_vector_store,
    mock_embedder,
    mock_reranker,
):
    """RAGService fetches top_k*3 candidates, fuses via RRF, reranks to top_k, and returns SourceItems."""
    pdf_hash = "test_hybrid_doc"
    texts = [
        f"Chunk {i}: operating systems concept number {i} with ERR_CODE_{i}"
        for i in range(8)
    ]
    embeddings = mock_embedder.encode_batch(texts)
    vectors = [
        {
            "id": f"{pdf_hash}_{i}",
            "values": emb.tolist(),
            "metadata": {
                "text": txt,
                "pdf_hash": pdf_hash,
                "chunk_id": i,
                "page": i + 1,
            },
        }
        for i, (txt, emb) in enumerate(zip(texts, embeddings))
    ]
    mock_vector_store.upsert_vectors(vectors)

    bm25_chunks = [
        {
            "id": vec["id"],
            "text": vec["metadata"]["text"],
            "page": vec["metadata"]["page"],
            "pdf_hash": pdf_hash,
            "chunk_id": vec["metadata"]["chunk_id"],
        }
        for vec in vectors
    ]
    mock_rag_service.bm25_store.build_and_save(pdf_hash, bm25_chunks)

    # Spy on vector_store.query to verify top_k * 3 candidate fetch
    requested_top_ks: list[int] = []
    original_query = mock_vector_store.query

    def tracked_query(vector, *, pdf_hash: str, top_k: int = 5):
        requested_top_ks.append(top_k)
        return original_query(vector, pdf_hash=pdf_hash, top_k=top_k)

    mock_vector_store.query = tracked_query

    result = mock_rag_service.query("ERR_CODE_3", pdf_hash, top_k=2)

    assert requested_top_ks == [6]  # top_k * 3
    assert mock_reranker.call_count == 1
    assert mock_reranker.last_query == "ERR_CODE_3"
    assert 6 <= mock_reranker.last_input_count <= 15

    sources = result["sources"]
    assert len(sources) == 2
    assert all(isinstance(src, SourceItem) for src in sources)
    # MockReranker assigns scores 0.95, 0.90, ...
    assert sources[0].score == 0.95
    assert sources[1].score == 0.9
