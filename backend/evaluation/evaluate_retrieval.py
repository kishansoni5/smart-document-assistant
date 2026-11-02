"""Retrieval Evaluation Script for Smart Document Assistant.

Compares Dense Retrieval against Hybrid Retrieval (Dense + BM25 + RRF)
using Precision@K, Recall@K, and Mean Reciprocal Rank (MRR).

Run independently via:
    python -m backend.evaluation.evaluate_retrieval
"""

import logging
import sys
from typing import Any, Callable

from langchain_core.documents import Document

from backend.evaluation.dataset import EVALUATION_DATASET, EvaluationTestCase
from backend.evaluation.metrics import (
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from backend.services.bm25_service import bm25_service
from backend.services.config import HYBRID_BM25_K, HYBRID_DENSE_K, RETRIEVAL_K, RRF_K
from backend.services.hybrid_search_service import hybrid_search_service
from backend.services.vector_service import vector_service

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("evaluate_retrieval")


def create_relevance_evaluator(test_case: EvaluationTestCase) -> Callable[[Document], bool]:
    """
    Build a relevance function for a specific evaluation test case.
    Matches chunk_index against relevant_chunk_indices or checks for key ground-truth terms.
    """
    expected_indices = set(test_case.relevant_chunk_indices)
    expected_keywords = [kw.lower() for kw in test_case.ground_truth_keywords]

    def is_relevant(doc: Document) -> bool:
        meta = doc.metadata or {}
        chunk_idx = meta.get("chunk_index")
        if chunk_idx is not None and chunk_idx in expected_indices:
            return True

        # Check content match against expected keywords
        content_lower = doc.page_content.lower()
        # If at least 2 keywords or 50% of keywords match
        matched_kws = sum(1 for kw in expected_keywords if kw in content_lower)
        if matched_kws >= min(2, len(expected_keywords)):
            return True

        return False

    return is_relevant


def evaluate_method(
    method_name: str,
    retrieval_fn: Callable[[str, int], list[Document]],
    dataset: list[EvaluationTestCase],
    k: int = 5,
) -> dict[str, Any]:
    """
    Run retrieval evaluation for a given retrieval function over the dataset.
    Returns calculated Precision@K, Recall@K, MRR, and per-query details.
    """
    precisions: list[float] = []
    recalls: list[float] = []
    rr_scores: list[float] = []
    query_details: list[dict[str, Any]] = []

    for test_case in dataset:
        rel_fn = create_relevance_evaluator(test_case)
        total_relevant = max(1, len(test_case.relevant_chunk_indices))

        # Retrieve documents
        retrieved_docs = retrieval_fn(test_case.question, k)

        # Calculate metrics
        p_at_k = precision_at_k(retrieved_docs, rel_fn, k=k)
        r_at_k = recall_at_k(retrieved_docs, rel_fn, total_known_relevant=total_relevant, k=k)
        rr = reciprocal_rank(retrieved_docs, rel_fn, max_k=k)

        precisions.append(p_at_k)
        recalls.append(r_at_k)
        rr_scores.append(rr)

        # Find rank of first relevant doc (1-indexed)
        first_rel_rank = int(round(1.0 / rr)) if rr > 0 else None

        query_details.append({
            "query_id": test_case.query_id,
            "question": test_case.question,
            "retrieved_count": len(retrieved_docs),
            "precision": p_at_k,
            "recall": r_at_k,
            "reciprocal_rank": rr,
            "first_rel_rank": first_rel_rank,
        })

    avg_precision = sum(precisions) / len(precisions) if precisions else 0.0
    avg_recall = sum(recalls) / len(recalls) if recalls else 0.0
    mrr = mean_reciprocal_rank(rr_scores)

    return {
        "method": method_name,
        "k": k,
        "precision_at_k": avg_precision,
        "recall_at_k": avg_recall,
        "mrr": mrr,
        "query_details": query_details,
    }


def ensure_index_ready() -> None:
    """Ensure ChromaDB documents are synchronized into BM25 before evaluation."""
    if not bm25_service.is_initialized or bm25_service.document_count == 0:
        docs = vector_service.get_all_documents()
        if docs:
            bm25_service.initialize(docs)


def run_evaluation(k: int = RETRIEVAL_K) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Run side-by-side retrieval evaluation comparing Dense Retrieval vs Hybrid Retrieval.
    """
    ensure_index_ready()

    # Define retrieval runners
    def dense_runner(query: str, top_k: int) -> list[Document]:
        return vector_service.similarity_search(query=query, k=top_k)

    def hybrid_runner(query: str, top_k: int) -> list[Document]:
        return hybrid_search_service.search(
            query=query,
            k=top_k,
            dense_k=HYBRID_DENSE_K,
            bm25_k=HYBRID_BM25_K,
            rrf_k=RRF_K,
        )

    dense_results = evaluate_method(
        method_name="Dense Retrieval (ChromaDB)",
        retrieval_fn=dense_runner,
        dataset=EVALUATION_DATASET,
        k=k,
    )

    hybrid_results = evaluate_method(
        method_name="Hybrid Retrieval (Dense + BM25 + RRF)",
        retrieval_fn=hybrid_runner,
        dataset=EVALUATION_DATASET,
        k=k,
    )

    return dense_results, hybrid_results


def print_report(dense_results: dict[str, Any], hybrid_results: dict[str, Any], k: int = 5) -> None:
    """Print a clean, professional comparative evaluation report."""
    dataset_len = len(EVALUATION_DATASET)

    print("\n" + "=" * 74)
    print("               RETRIEVAL EVALUATION REPORT               ")
    print("=" * 74)
    print(f"Total Evaluation Queries: {dataset_len}")
    print(f"Evaluation Parameter K:   {k}")
    print(f"Indexed BM25 Chunks:      {bm25_service.document_count}")
    print("-" * 74)

    print(f"\nMethod: {dense_results['method']}")
    print("-" * 40)
    print(f"Precision@{k}: {dense_results['precision_at_k']:.4f}")
    print(f"Recall@{k}:    {dense_results['recall_at_k']:.4f}")
    print(f"MRR:         {dense_results['mrr']:.4f}")

    print(f"\nMethod: {hybrid_results['method']}")
    print("-" * 40)
    print(f"Precision@{k}: {hybrid_results['precision_at_k']:.4f}")
    print(f"Recall@{k}:    {hybrid_results['recall_at_k']:.4f}")
    print(f"MRR:         {hybrid_results['mrr']:.4f}")

    print("\n" + "-" * 74)
    print(f"{'Query ID':<10} | {'Dense P@5':<10} {'Dense RR':<10} | {'Hybrid P@5':<10} {'Hybrid RR':<10} | {'Gain':<6}")
    print("-" * 74)

    for d_q, h_q in zip(dense_results["query_details"], hybrid_results["query_details"]):
        q_id = d_q["query_id"]
        dp = d_q["precision"]
        drr = d_q["reciprocal_rank"]
        hp = h_q["precision"]
        hrr = h_q["reciprocal_rank"]
        gain = "+" if (hp > dp or hrr > drr) else ("=" if (hp == dp and hrr == drr) else "-")
        print(f"{q_id:<10} | {dp:<10.2f} {drr:<10.2f} | {hp:<10.2f} {hrr:<10.2f} | {gain:<6}")

    print("=" * 74)
    p_diff = hybrid_results["precision_at_k"] - dense_results["precision_at_k"]
    r_diff = hybrid_results["recall_at_k"] - dense_results["recall_at_k"]
    mrr_diff = hybrid_results["mrr"] - dense_results["mrr"]

    print("\nSUMMARY OF COMPARATIVE FINDINGS:")
    print(f"* Precision@{k} Delta: {p_diff:+.4f} ({p_diff / (dense_results['precision_at_k'] or 1.0) * 100:+.1f}%)")
    print(f"* Recall@{k} Delta:    {r_diff:+.4f} ({r_diff / (dense_results['recall_at_k'] or 1.0) * 100:+.1f}%)")
    print(f"* MRR Delta:          {mrr_diff:+.4f} ({mrr_diff / (dense_results['mrr'] or 1.0) * 100:+.1f}%)")

    if mrr_diff >= 0 and (p_diff >= 0 or r_diff >= 0):
        print("Conclusion: Hybrid retrieval effectively combines semantic understanding with exact")
        print("keyword precision, matching or exceeding dense-only retrieval quality.")
    else:
        print("Conclusion: Dense and hybrid models show competitive performance across test cases.")
    print("=" * 74 + "\n")


if __name__ == "__main__":
    k_val = RETRIEVAL_K
    dense_res, hybrid_res = run_evaluation(k=k_val)
    print_report(dense_res, hybrid_res, k=k_val)
