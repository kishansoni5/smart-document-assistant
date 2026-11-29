"""Hybrid Search Service combining Dense Semantic Retrieval and Sparse BM25 via Reciprocal Rank Fusion (RRF)."""

import hashlib
import logging
from typing import Optional

from langchain_core.documents import Document

from backend.services.bm25_service import BM25Service, bm25_service
from backend.services.config import (
    HYBRID_BM25_K,
    HYBRID_DENSE_K,
    RETRIEVAL_K,
    RRF_K,
    USE_HYBRID_SEARCH,
)
from backend.services.vector_service import VectorService, vector_service

logger = logging.getLogger(__name__)


def generate_chunk_key(doc: Document) -> str:
    """
    Generate a deterministic unique key for a document chunk.
    Uses metadata identifiers if present; falls back to content hash.
    """
    doc_id = doc.metadata.get("document_id")
    page = doc.metadata.get("page")
    chunk_idx = doc.metadata.get("chunk_index")

    if doc_id is not None and page is not None and chunk_idx is not None:
        return f"{doc_id}_p{page}_c{chunk_idx}"

    content_hash = hashlib.sha256(doc.page_content.strip().encode("utf-8")).hexdigest()[:16]
    return f"{doc_id or 'unknown'}_{content_hash}"


class HybridSearchService:
    """
    Combines dense semantic vector retrieval with sparse BM25 keyword retrieval
    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        vector_svc: Optional[VectorService] = None,
        bm25_svc: Optional[BM25Service] = None,
    ) -> None:
        self.vector_service = vector_svc or vector_service
        self.bm25_service = bm25_svc or bm25_service

    def retrieve_dense(
        self,
        query: str,
        k: int = HYBRID_DENSE_K,
        document_id: Optional[str] = None,
    ) -> list[Document]:
        """Retrieve candidate chunks from the dense ChromaDB vector store."""
        try:
            return self.vector_service.similarity_search(query=query, k=k, document_id=document_id)
        except Exception as e:
            logger.error(f"Error during dense retrieval: {e}")
            return []

    def retrieve_sparse(
        self,
        query: str,
        k: int = HYBRID_BM25_K,
        document_id: Optional[str] = None,
    ) -> list[Document]:
        """Retrieve candidate chunks from the sparse BM25 index."""
        try:
            return self.bm25_service.search(query=query, k=k, document_id=document_id)
        except Exception as e:
            logger.error(f"Error during BM25 sparse retrieval: {e}")
            return []

    @staticmethod
    def reciprocal_rank_fusion(
        dense_results: list[Document],
        sparse_results: list[Document],
        k: int = RETRIEVAL_K,
        rrf_k: int = RRF_K,
    ) -> list[Document]:
        """
        Combine dense and sparse ranked lists using Reciprocal Rank Fusion (RRF).

        Formula:
            RRF_score(d) = sum_{m in {dense, sparse}} (1.0 / (rrf_k + rank_m(d)))
            where rank_m(d) is 1-indexed rank of document d in ranking list m.

        Args:
            dense_results: Ranked list of documents from dense vector search.
            sparse_results: Ranked list of documents from BM25 keyword search.
            k: Number of final fused documents to return.
            rrf_k: Smoothing constant (standard default is 60).

        Returns:
            list[Document]: Deduplicated, reranked documents with fusion metadata.
        """
        if not dense_results and not sparse_results:
            return []

        # Map: chunk_key -> {"doc": Document, "score": float, "dense_rank": Optional[int], "bm25_rank": Optional[int]}
        chunk_map: dict[str, dict] = {}

        # 1. Process dense ranked candidates
        for rank, doc in enumerate(dense_results, start=1):
            key = generate_chunk_key(doc)
            rrf_contrib = 1.0 / (rrf_k + rank)
            if key not in chunk_map:
                chunk_map[key] = {
                    "doc": Document(page_content=doc.page_content, metadata=dict(doc.metadata)),
                    "score": rrf_contrib,
                    "dense_rank": rank,
                    "bm25_rank": None,
                }
            else:
                chunk_map[key]["score"] += rrf_contrib
                chunk_map[key]["dense_rank"] = rank

        # 2. Process sparse (BM25) ranked candidates
        for rank, doc in enumerate(sparse_results, start=1):
            key = generate_chunk_key(doc)
            rrf_contrib = 1.0 / (rrf_k + rank)
            if key not in chunk_map:
                chunk_map[key] = {
                    "doc": Document(page_content=doc.page_content, metadata=dict(doc.metadata)),
                    "score": rrf_contrib,
                    "dense_rank": None,
                    "bm25_rank": rank,
                }
            else:
                chunk_map[key]["score"] += rrf_contrib
                chunk_map[key]["bm25_rank"] = rank

        # 3. Sort candidates descending by fused RRF score
        fused_items = sorted(
            chunk_map.values(),
            key=lambda item: item["score"],
            reverse=True,
        )

        # 4. Attach fusion diagnostics to document metadata
        final_docs: list[Document] = []
        for item in fused_items[:k]:
            doc = item["doc"]
            doc.metadata["rrf_score"] = round(item["score"], 6)
            doc.metadata["dense_rank"] = item["dense_rank"]
            doc.metadata["bm25_rank"] = item["bm25_rank"]
            final_docs.append(doc)

        logger.info(
            f"RRF fusion completed: {len(dense_results)} dense + {len(sparse_results)} sparse "
            f"-> {len(final_docs)} fused results (top RRF score: {final_docs[0].metadata['rrf_score'] if final_docs else 0})"
        )
        return final_docs

    def search(
        self,
        query: str,
        k: int = RETRIEVAL_K,
        dense_k: int = HYBRID_DENSE_K,
        bm25_k: int = HYBRID_BM25_K,
        rrf_k: int = RRF_K,
        document_id: Optional[str] = None,
    ) -> list[Document]:
        """
        Execute full Hybrid Search pipeline:
        1. Query dense ChromaDB embeddings.
        2. Query sparse BM25 Okapi keyword index.
        3. Fuse rankings via Reciprocal Rank Fusion.
        Optionally filters candidate chunks to a specific document_id.
        """
        clean_query = query.strip()
        if not clean_query:
            return []

        # If hybrid search is globally disabled via config, fallback to dense search
        if not USE_HYBRID_SEARCH:
            logger.info("Hybrid search disabled via USE_HYBRID_SEARCH; using dense retrieval only.")
            return self.retrieve_dense(clean_query, k=k, document_id=document_id)

        dense_candidates = self.retrieve_dense(clean_query, k=dense_k, document_id=document_id)
        sparse_candidates = self.retrieve_sparse(clean_query, k=bm25_k, document_id=document_id)

        return self.reciprocal_rank_fusion(
            dense_results=dense_candidates,
            sparse_results=sparse_candidates,
            k=k,
            rrf_k=rrf_k,
        )


# Singleton instance for application-wide use
hybrid_search_service = HybridSearchService()
