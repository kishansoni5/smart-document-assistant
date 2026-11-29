"""BM25 Sparse Keyword Retrieval Service for Smart Document Assistant.

Provides in-memory BM25Okapi index synchronization, thread-safe updates on
upload and deletion, and keyword-based document retrieval.
"""

import logging
import re
from threading import RLock
from typing import Optional

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from backend.services.config import HYBRID_BM25_K

logger = logging.getLogger(__name__)


def default_tokenizer(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric words."""
    if not text:
        return []
    return re.findall(r"\w+", text.lower())


class BM25Service:
    """
    Manages in-memory BM25 keyword index over document chunks.
    Ensures index synchronization when documents are added or deleted.
    """

    def __init__(self) -> None:
        self._lock = RLock()
        self._documents: list[Document] = []
        self._corpus_tokens: list[list[str]] = []
        self._bm25: Optional[BM25Okapi] = None
        self._initialized: bool = False

    @property
    def is_initialized(self) -> bool:
        """Check if BM25 index has been initialized."""
        with self._lock:
            return self._initialized

    @property
    def document_count(self) -> int:
        """Return total number of chunks currently indexed in BM25."""
        with self._lock:
            return len(self._documents)

    def _rebuild_index_unlocked(self) -> None:
        """Internal helper to rebuild BM25Okapi model from current document list (must hold lock)."""
        if not self._documents:
            self._bm25 = None
            self._corpus_tokens = []
            return

        self._corpus_tokens = [
            default_tokenizer(doc.page_content) for doc in self._documents
        ]
        self._bm25 = BM25Okapi(self._corpus_tokens)
        # Ensure positive IDF floor for small-corpus edge cases (e.g. N <= 2)
        # Standard IR practice so matching query terms always yield positive relevance scores
        for word, val in self._bm25.idf.items():
            if val <= 0.0:
                self._bm25.idf[word] = 0.25

        logger.info(f"Rebuilt BM25 index with {len(self._documents)} chunks")

    def initialize(self, documents: list[Document]) -> None:
        """
        Initialize the BM25 index with an initial set of document chunks.
        Replaces any existing index.
        """
        with self._lock:
            self._documents = [
                Document(page_content=doc.page_content, metadata=dict(doc.metadata))
                for doc in documents
                if doc.page_content and doc.page_content.strip()
            ]
            self._rebuild_index_unlocked()
            self._initialized = True
            logger.info(f"BM25Service initialized with {len(self._documents)} chunks")

    def add_documents(self, documents: list[Document]) -> int:
        """
        Add new document chunks to the BM25 index and rebuild.
        
        Returns:
            int: Number of valid chunks added.
        """
        if not documents:
            return 0

        valid_docs = [
            Document(page_content=doc.page_content, metadata=dict(doc.metadata))
            for doc in documents
            if doc.page_content and doc.page_content.strip()
        ]
        if not valid_docs:
            return 0

        with self._lock:
            self._documents.extend(valid_docs)
            self._rebuild_index_unlocked()
            self._initialized = True
            logger.info(
                f"Added {len(valid_docs)} chunks to BM25 index. Total: {len(self._documents)}"
            )
            return len(valid_docs)

    def delete_by_document_id(self, document_id: str) -> int:
        """
        Remove all chunks associated with document_id and rebuild BM25 index.
        
        Returns:
            int: Number of chunks removed.
        """
        with self._lock:
            initial_count = len(self._documents)
            self._documents = [
                doc for doc in self._documents
                if doc.metadata.get("document_id") != document_id
            ]
            removed_count = initial_count - len(self._documents)
            if removed_count > 0:
                self._rebuild_index_unlocked()
                logger.info(
                    f"Removed {removed_count} chunks from BM25 for document_id '{document_id}'. Remaining: {len(self._documents)}"
                )
            return removed_count

    def search(
        self,
        query: str,
        k: int = HYBRID_BM25_K,
        document_id: Optional[str] = None,
    ) -> list[Document]:
        """
        Perform BM25 keyword search for query and return top-K documents.
        Documents with zero keyword match (score <= 0.0) are filtered out.
        Optionally filters results to a specific document_id.
        """
        if not query or not query.strip():
            return []

        tokenized_query = default_tokenizer(query)
        if not tokenized_query:
            return []

        with self._lock:
            if not self._bm25 or not self._documents:
                logger.debug("BM25 index is empty; search returning empty list.")
                return []

            # Compute BM25 relevance scores
            scores = self._bm25.get_scores(tokenized_query)

            # Pair with documents and filter non-positive scores
            scored_docs: list[tuple[float, int, Document]] = []
            for idx, score in enumerate(scores):
                if score > 0.0:
                    doc = self._documents[idx]
                    if document_id and doc.metadata.get("document_id") != document_id:
                        continue
                    # Create a copy with bm25 score in metadata
                    doc_copy = Document(
                        page_content=doc.page_content,
                        metadata=dict(doc.metadata),
                    )
                    doc_copy.metadata["bm25_score"] = float(score)
                    scored_docs.append((score, idx, doc_copy))

            # Sort descending by BM25 score
            scored_docs.sort(key=lambda x: x[0], reverse=True)

            results = [item[2] for item in scored_docs[:k]]
            logger.info(
                f"BM25 search for '{query[:40]}' returned {len(results)} matches (requested k={k})"
            )
            return results

    def clear(self) -> None:
        """Clear all indexed documents and reset BM25 state."""
        with self._lock:
            self._documents = []
            self._corpus_tokens = []
            self._bm25 = None
            self._initialized = False
            logger.info("BM25 index cleared.")


# Singleton instance for application-wide use
bm25_service = BM25Service()
