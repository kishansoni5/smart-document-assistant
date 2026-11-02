"""Retrieval Evaluation Metrics for Smart Document Assistant.

Implements standard Information Retrieval (IR) evaluation metrics:
- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)
"""

from typing import Any, Callable, Sequence
from langchain_core.documents import Document


def is_chunk_relevant(
    retrieved_chunk: Document,
    relevant_identifiers: Sequence[str],
    relevant_keywords: Sequence[str] = (),
) -> bool:
    """
    Determine whether a retrieved chunk matches ground-truth relevance criteria.
    
    A chunk is considered relevant if:
    1. Its chunk key or document_id/page/chunk_index matches any identifier in `relevant_identifiers`, OR
    2. Any required keyword in `relevant_keywords` appears in its page_content (case-insensitive).
    """
    meta = retrieved_chunk.metadata or {}
    chunk_idx = meta.get("chunk_index")
    doc_id = meta.get("document_id", "")
    page = meta.get("page", 1)

    # Check identifier matches
    for ident in relevant_identifiers:
        if ident == f"c{chunk_idx}" or ident == str(chunk_idx):
            return True
        if ident == f"{doc_id}_p{page}_c{chunk_idx}":
            return True
        if ident in str(meta.get("filename", "")):
            # If identifier specifies a filename with chunk
            pass

    # Check keyword matches if provided
    if relevant_keywords:
        content_lower = retrieved_chunk.page_content.lower()
        if any(kw.lower() in content_lower for kw in relevant_keywords):
            return True

    return False


def precision_at_k(
    retrieved_docs: Sequence[Document],
    is_relevant_fn: Callable[[Document], bool],
    k: int = 5,
) -> float:
    """
    Calculate Precision@K: Proportion of top-K retrieved documents that are relevant.

    Formula:
        Precision@K = |{d in top-K : d is relevant}| / K

    If fewer than K documents were retrieved, the denominator is the number of
    retrieved documents (or K, per standard IR definition). Here we use min(k, len(retrieved))
    if len > 0, else 0.0.
    """
    if not retrieved_docs or k <= 0:
        return 0.0

    eval_docs = retrieved_docs[:k]
    relevant_count = sum(1 for doc in eval_docs if is_relevant_fn(doc))
    return relevant_count / float(k)


def recall_at_k(
    retrieved_docs: Sequence[Document],
    is_relevant_fn: Callable[[Document], bool],
    total_known_relevant: int,
    k: int = 5,
) -> float:
    """
    Calculate Recall@K: Proportion of all known relevant documents retrieved in top-K.

    Formula:
        Recall@K = |{d in top-K : d is relevant}| / |Total Known Relevant Documents|

    If total_known_relevant is 0, returns 0.0.
    """
    if not retrieved_docs or total_known_relevant <= 0 or k <= 0:
        return 0.0

    eval_docs = retrieved_docs[:k]
    relevant_count = sum(1 for doc in eval_docs if is_relevant_fn(doc))
    return min(1.0, relevant_count / float(total_known_relevant))


def reciprocal_rank(
    retrieved_docs: Sequence[Document],
    is_relevant_fn: Callable[[Document], bool],
    max_k: int = 20,
) -> float:
    """
    Calculate Reciprocal Rank (RR) for a single query.

    Formula:
        RR = 1.0 / rank of first relevant result (1-indexed)
        RR = 0.0 if no relevant result is found within max_k.
    """
    if not retrieved_docs:
        return 0.0

    for rank, doc in enumerate(retrieved_docs[:max_k], start=1):
        if is_relevant_fn(doc):
            return 1.0 / float(rank)

    return 0.0


def mean_reciprocal_rank(reciprocal_ranks: Sequence[float]) -> float:
    """
    Calculate Mean Reciprocal Rank (MRR) across all queries.

    Formula:
        MRR = (1 / |Q|) * sum_{q in Q} RR(q)
    """
    if not reciprocal_ranks:
        return 0.0
    return sum(reciprocal_ranks) / float(len(reciprocal_ranks))
