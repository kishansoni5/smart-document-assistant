"""Unit tests for Hybrid Search, BM25 indexing, and Reciprocal Rank Fusion (RRF)."""

import pytest
from langchain_core.documents import Document

from backend.services.bm25_service import BM25Service, default_tokenizer
from backend.services.hybrid_search_service import HybridSearchService, generate_chunk_key


def test_default_tokenizer():
    """Verify tokenizer lowercases, extracts words, and handles punctuation."""
    text = "FastAPI & ChromaDB! Python 3.11 RAG-Pipeline."
    tokens = default_tokenizer(text)
    assert "fastapi" in tokens
    assert "chromadb" in tokens
    assert "python" in tokens
    assert "rag" in tokens
    assert "pipeline" in tokens
    assert default_tokenizer("") == []


def test_bm25_service_lifecycle():
    """Verify BM25 initialization, addition, search, and deletion synchronization."""
    bm25 = BM25Service()

    doc1 = Document(
        page_content="FastAPI is a modern web framework for Python.",
        metadata={"document_id": "doc_1", "page": 1, "chunk_index": 0},
    )
    doc2 = Document(
        page_content="ChromaDB provides persistent vector embeddings for RAG.",
        metadata={"document_id": "doc_1", "page": 1, "chunk_index": 1},
    )
    doc3 = Document(
        page_content="PostgreSQL and SQLite are relational databases.",
        metadata={"document_id": "doc_2", "page": 1, "chunk_index": 0},
    )

    # 1. Initialize
    bm25.initialize([doc1, doc2])
    assert bm25.document_count == 2

    # 2. Search match
    results = bm25.search("FastAPI Python", k=2)
    assert len(results) >= 1
    assert "FastAPI" in results[0].page_content
    assert results[0].metadata["document_id"] == "doc_1"
    assert "bm25_score" in results[0].metadata
    assert results[0].metadata["bm25_score"] > 0

    # 3. Search non-match returns empty
    no_results = bm25.search("nonexistent_random_token_xyz")
    assert len(no_results) == 0

    # 4. Add documents (Upload synchronization)
    bm25.add_documents([doc3])
    assert bm25.document_count == 3
    db_results = bm25.search("PostgreSQL relational")
    assert len(db_results) >= 1
    assert db_results[0].metadata["document_id"] == "doc_2"

    # 5. Delete document (Deletion synchronization)
    removed = bm25.delete_by_document_id("doc_1")
    assert removed == 2
    assert bm25.document_count == 1
    # Search for doc_1 terms should now return 0 results
    assert len(bm25.search("FastAPI")) == 0
    # Search for doc_2 terms should still work
    assert len(bm25.search("PostgreSQL")) == 1

    # 6. Clear index
    bm25.clear()
    assert bm25.document_count == 0
    assert len(bm25.search("PostgreSQL")) == 0


def test_generate_chunk_key():
    """Verify deterministic chunk keys for deduplication."""
    doc_with_meta = Document(
        page_content="Some content",
        metadata={"document_id": "doc123", "page": 2, "chunk_index": 4},
    )
    assert generate_chunk_key(doc_with_meta) == "doc123_p2_c4"

    doc_without_meta = Document(page_content="Hello World")
    key = generate_chunk_key(doc_without_meta)
    assert "unknown_" in key


def test_reciprocal_rank_fusion_scoring():
    """Verify mathematical correctness of Reciprocal Rank Fusion."""
    doc_a = Document(
        page_content="Document Alpha - Microservices",
        metadata={"document_id": "doc_a", "page": 1, "chunk_index": 0},
    )
    doc_b = Document(
        page_content="Document Beta - Database Indexing",
        metadata={"document_id": "doc_b", "page": 1, "chunk_index": 0},
    )
    doc_c = Document(
        page_content="Document Gamma - Kubernetes Deployment",
        metadata={"document_id": "doc_c", "page": 1, "chunk_index": 0},
    )

    # Dense ranking: [doc_a (rank 1), doc_b (rank 2)]
    dense_results = [doc_a, doc_b]

    # Sparse ranking: [doc_b (rank 1), doc_c (rank 2)]
    sparse_results = [doc_b, doc_c]

    rrf_k = 60
    fused = HybridSearchService.reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results,
        k=5,
        rrf_k=rrf_k,
    )

    assert len(fused) == 3

    # Theoretical Scores:
    # doc_a: rank 1 dense, None sparse => 1 / (60 + 1) = 1/61 ~= 0.016393
    # doc_b: rank 2 dense, rank 1 sparse => 1 / (60 + 2) + 1 / (60 + 1) = 1/62 + 1/61 ~= 0.016129 + 0.016393 = 0.032522
    # doc_c: None dense, rank 2 sparse => 1 / (60 + 2) = 1/62 ~= 0.016129

    # doc_b MUST be ranked first because it appears in both lists!
    assert fused[0].metadata["document_id"] == "doc_b"
    assert fused[0].metadata["dense_rank"] == 2
    assert fused[0].metadata["bm25_rank"] == 1
    assert pytest.approx(fused[0].metadata["rrf_score"], rel=1e-3) == (1 / 62 + 1 / 61)

    # doc_a ranked 2nd
    assert fused[1].metadata["document_id"] == "doc_a"
    assert fused[1].metadata["dense_rank"] == 1
    assert fused[1].metadata["bm25_rank"] is None
    assert pytest.approx(fused[1].metadata["rrf_score"], rel=1e-3) == (1 / 61)

    # doc_c ranked 3rd
    assert fused[2].metadata["document_id"] == "doc_c"
    assert fused[2].metadata["dense_rank"] is None
    assert fused[2].metadata["bm25_rank"] == 2
    assert pytest.approx(fused[2].metadata["rrf_score"], rel=1e-3) == (1 / 62)


def test_reciprocal_rank_fusion_empty_and_edge_cases():
    """Verify RRF handles empty candidate lists gracefully."""
    # Both empty
    assert HybridSearchService.reciprocal_rank_fusion([], [], k=5) == []

    doc = Document(
        page_content="Single chunk",
        metadata={"document_id": "d1", "page": 1, "chunk_index": 0},
    )

    # Dense only
    dense_only = HybridSearchService.reciprocal_rank_fusion([doc], [], k=5)
    assert len(dense_only) == 1
    assert dense_only[0].metadata["dense_rank"] == 1
    assert dense_only[0].metadata["bm25_rank"] is None

    # Sparse only
    sparse_only = HybridSearchService.reciprocal_rank_fusion([], [doc], k=5)
    assert len(sparse_only) == 1
    assert sparse_only[0].metadata["bm25_rank"] == 1
    assert sparse_only[0].metadata["dense_rank"] is None


def test_bm25_document_id_filtering():
    """Verify BM25 search restricts results when document_id filter is passed."""
    bm25 = BM25Service()
    doc1 = Document(
        page_content="Python architecture and design patterns",
        metadata={"document_id": "doc_alpha", "page": 1, "chunk_index": 0},
    )
    doc2 = Document(
        page_content="Python testing and CI/CD pipelines",
        metadata={"document_id": "doc_beta", "page": 1, "chunk_index": 0},
    )
    bm25.initialize([doc1, doc2])

    # Unfiltered search returns both
    all_res = bm25.search("Python", k=5)
    assert len(all_res) == 2

    # Filtered to doc_alpha
    alpha_res = bm25.search("Python", k=5, document_id="doc_alpha")
    assert len(alpha_res) == 1
    assert alpha_res[0].metadata["document_id"] == "doc_alpha"

    # Filtered to doc_beta
    beta_res = bm25.search("Python", k=5, document_id="doc_beta")
    assert len(beta_res) == 1
    assert beta_res[0].metadata["document_id"] == "doc_beta"
