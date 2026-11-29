"""Vector service for HuggingFace embeddings and persistent ChromaDB storage."""

import logging
from threading import RLock
from typing import Optional

from chromadb.config import Settings
from langchain_core.documents import Document

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

from backend.services.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    EMBEDDING_MODEL_NAME,
    RETRIEVAL_FETCH_K,
    RETRIEVAL_K,
    RETRIEVAL_LAMBDA_MULT,
)

logger = logging.getLogger(__name__)


class VectorService:
    """Manages local embedding generation and ChromaDB vector operations."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._embeddings: Optional[HuggingFaceEmbeddings] = None
        self._vector_store: Optional[Chroma] = None

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """Lazy-loaded HuggingFace embeddings running locally."""
        if self._embeddings is None:
            with self._lock:
                if self._embeddings is None:
                    logger.info(
                        f"Initializing HuggingFaceEmbeddings with model: {EMBEDDING_MODEL_NAME}"
                    )
                    model_kwargs = {"device": "cpu"}
                    from pathlib import Path
                    _hf_cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2"
                    if _hf_cache.exists():
                        model_kwargs["local_files_only"] = True

                    self._embeddings = HuggingFaceEmbeddings(
                        model_name=EMBEDDING_MODEL_NAME,
                        model_kwargs=model_kwargs,
                        encode_kwargs={"normalize_embeddings": True},
                    )
        return self._embeddings

    @property
    def vector_store(self) -> Chroma:
        """Lazy-loaded persistent Chroma vector store."""
        if self._vector_store is None:
            with self._lock:
                if self._vector_store is None:
                    logger.info(
                        f"Connecting to ChromaDB at '{CHROMA_DIR}' with collection '{CHROMA_COLLECTION_NAME}'"
                    )
                    self._vector_store = Chroma(
                        collection_name=CHROMA_COLLECTION_NAME,
                        embedding_function=self.embeddings,
                        persist_directory=str(CHROMA_DIR),
                        client_settings=Settings(anonymized_telemetry=False, is_persistent=True),
                    )
        return self._vector_store

    def add_documents(self, documents: list[Document]) -> list[str]:
        """
        Add document chunks to ChromaDB with generated unique IDs.
        
        Returns:
            list[str]: The list of assigned chunk IDs.
        """
        if not documents:
            logger.warning("No documents provided to add to vector store.")
            return []

        # Generate deterministic, unique chunk IDs
        ids: list[str] = []
        for i, doc in enumerate(documents):
            doc_id = doc.metadata.get("document_id", "unknown")
            page = doc.metadata.get("page", 1)
            chunk_idx = doc.metadata.get("chunk_index", i)
            ids.append(f"{doc_id}_p{page}_c{chunk_idx}")

        with self._lock:
            logger.info(f"Adding {len(documents)} document chunks to ChromaDB")
            self.vector_store.add_documents(documents=documents, ids=ids)

        return ids

    def similarity_search(
        self,
        query: str,
        k: int = RETRIEVAL_K,
        document_id: Optional[str] = None,
    ) -> list[Document]:
        """
        Retrieve relevant document chunks using standard dense similarity search.
        Serves as the dense candidate generator for hybrid search and evaluation.
        Optionally filters results to a specific document_id.
        """
        if not query or not query.strip():
            return []

        with self._lock:
            try:
                count = self.vector_store._collection.count()
                if count == 0:
                    logger.info("ChromaDB collection is empty. Dense search returned 0 documents.")
                    return []
            except Exception as e:
                logger.warning(f"Unable to read collection count: {e}")

            effective_k = min(k, count) if 'count' in locals() and count > 0 else k
            if effective_k <= 0:
                return []

            logger.info(
                f"Performing dense similarity search: query='{query[:50]}...', k={effective_k}, doc_filter={document_id}"
            )
            search_kwargs = {"query": query, "k": effective_k}
            if document_id:
                search_kwargs["filter"] = {"document_id": document_id}

            retrieved_docs = self.vector_store.similarity_search(**search_kwargs)

        logger.info(f"Retrieved {len(retrieved_docs)} chunks from dense similarity search")
        return retrieved_docs

    def get_all_documents(self) -> list[Document]:
        """
        Retrieve all document chunks persisted in ChromaDB.
        Used to bootstrap and synchronize the BM25 sparse index on startup.
        """
        with self._lock:
            try:
                data = self.vector_store._collection.get(include=["documents", "metadatas"])
                docs: list[Document] = []
                contents = data.get("documents") or []
                metadatas = data.get("metadatas") or []
                for content, meta in zip(contents, metadatas):
                    if content:
                        docs.append(Document(page_content=content, metadata=meta or {}))
                logger.info(f"Retrieved {len(docs)} total document chunks from ChromaDB")
                return docs
            except Exception as e:
                logger.warning(f"Could not load all documents from ChromaDB: {e}")
                return []

    def retrieve_mmr(
        self,
        query: str,
        k: int = RETRIEVAL_K,
        fetch_k: int = RETRIEVAL_FETCH_K,
        lambda_mult: float = RETRIEVAL_LAMBDA_MULT,
        document_id: Optional[str] = None,
    ) -> list[Document]:
        """
        Retrieve relevant document chunks using Maximum Marginal Relevance (MMR).
        Balances relevance with diversity among retrieved chunks.
        Optionally filters results to a specific document_id.
        """
        if not query or not query.strip():
            return []

        with self._lock:
            # Check if collection is empty
            try:
                count = self.vector_store._collection.count()
                if count == 0:
                    logger.info("ChromaDB collection is empty. Retrieval returned 0 documents.")
                    return []
            except Exception as e:
                logger.warning(f"Unable to read collection count: {e}")

            # Adjust fetch_k if count is smaller than requested fetch_k
            effective_fetch_k = min(fetch_k, max(k, count)) if 'count' in locals() and count > 0 else fetch_k
            effective_k = min(k, effective_fetch_k)

            logger.info(
                f"Performing MMR retrieval: query='{query[:50]}...', k={effective_k}, fetch_k={effective_fetch_k}, doc_filter={document_id}"
            )
            mmr_kwargs = {
                "query": query,
                "k": effective_k,
                "fetch_k": effective_fetch_k,
                "lambda_mult": lambda_mult,
            }
            if document_id:
                mmr_kwargs["filter"] = {"document_id": document_id}

            retrieved_docs = self.vector_store.max_marginal_relevance_search(**mmr_kwargs)

        logger.info(f"Retrieved {len(retrieved_docs)} chunks from MMR search")
        return retrieved_docs

    def delete_by_document_id(self, document_id: str) -> int:
        """
        Delete all vector embeddings associated with a given document_id.
        
        Returns:
            int: Approximate count or 1 if deleted.
        """
        with self._lock:
            try:
                # Direct deletion through ChromaDB collection filter
                collection = self.vector_store._collection
                existing = collection.get(where={"document_id": document_id})
                ids_to_delete = existing.get("ids", []) if existing else []

                if ids_to_delete:
                    collection.delete(ids=ids_to_delete)
                    logger.info(
                        f"Deleted {len(ids_to_delete)} vectors for document_id {document_id}"
                    )
                    return len(ids_to_delete)
                else:
                    logger.info(f"No vectors found for document_id {document_id}")
                    return 0
            except Exception as e:
                logger.error(f"Error deleting vectors for document_id {document_id}: {e}")
                # Fallback to metadata where delete
                try:
                    self.vector_store._collection.delete(where={"document_id": document_id})
                    return 1
                except Exception as inner_e:
                    logger.error(f"Fallback deletion failed: {inner_e}")
                    raise


# Singleton instance for application-wide use
vector_service = VectorService()
