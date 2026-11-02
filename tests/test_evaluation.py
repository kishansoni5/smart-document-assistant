"""Unit tests for retrieval evaluation metrics and evaluation runner."""

import pytest
from langchain_core.documents import Document

from backend.evaluation.dataset import EVALUATION_DATASET, EvaluationTestCase
from backend.evaluation.evaluate_retrieval import create_relevance_evaluator, run_evaluation
from backend.evaluation.metrics import (
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_precision_at_k_calculation():
    """Verify Precision@K calculation with known ground-truth."""
    doc_rel = Document(page_content="Relevant", metadata={"is_rel": True})
    doc_irr = Document(page_content="Irrelevant", metadata={"is_rel": False})

    eval_fn = lambda d: d.metadata.get("is_rel", False)

    # 2 relevant out of 5 retrieved -> Precision@5 = 2/5 = 0.4
    retrieved = [doc_rel, doc_irr, doc_rel, doc_irr, doc_irr]
    assert precision_at_k(retrieved, eval_fn, k=5) == 0.40

    # 1 relevant out of 2 evaluated at k=2 -> Precision@2 = 1/2 = 0.5
    assert precision_at_k(retrieved, eval_fn, k=2) == 0.50

    # All relevant -> Precision@2 = 1.0
    assert precision_at_k([doc_rel, doc_rel], eval_fn, k=2) == 1.0

    # None relevant -> Precision = 0.0
    assert precision_at_k([doc_irr, doc_irr], eval_fn, k=2) == 0.0

    # Empty retrieved list
    assert precision_at_k([], eval_fn, k=5) == 0.0


def test_recall_at_k_calculation():
    """Verify Recall@K calculation."""
    doc_rel = Document(page_content="Relevant", metadata={"is_rel": True})
    doc_irr = Document(page_content="Irrelevant", metadata={"is_rel": False})

    eval_fn = lambda d: d.metadata.get("is_rel", False)

    # Total known relevant = 4, retrieved contains 2 in top 5 -> Recall@5 = 2/4 = 0.50
    retrieved = [doc_rel, doc_irr, doc_rel, doc_irr, doc_irr]
    assert recall_at_k(retrieved, eval_fn, total_known_relevant=4, k=5) == 0.50

    # Total known relevant = 2, retrieved contains 2 in top 2 -> Recall@2 = 2/2 = 1.0
    assert recall_at_k([doc_rel, doc_rel], eval_fn, total_known_relevant=2, k=2) == 1.0

    # Total known relevant = 0 edge case
    assert recall_at_k(retrieved, eval_fn, total_known_relevant=0, k=5) == 0.0

    # Empty retrieved
    assert recall_at_k([], eval_fn, total_known_relevant=3, k=5) == 0.0


def test_reciprocal_rank_calculation():
    """Verify Reciprocal Rank (RR) and Mean Reciprocal Rank (MRR)."""
    doc_rel = Document(page_content="Relevant", metadata={"is_rel": True})
    doc_irr = Document(page_content="Irrelevant", metadata={"is_rel": False})

    eval_fn = lambda d: d.metadata.get("is_rel", False)

    # First relevant at rank 1 -> RR = 1/1 = 1.0
    assert reciprocal_rank([doc_rel, doc_irr, doc_irr], eval_fn) == 1.0

    # First relevant at rank 2 -> RR = 1/2 = 0.5
    assert reciprocal_rank([doc_irr, doc_rel, doc_irr], eval_fn) == 0.5

    # First relevant at rank 3 -> RR = 1/3
    assert pytest.approx(reciprocal_rank([doc_irr, doc_irr, doc_rel], eval_fn), rel=1e-3) == (1 / 3)

    # No relevant document found -> RR = 0.0
    assert reciprocal_rank([doc_irr, doc_irr], eval_fn) == 0.0

    # Empty list -> RR = 0.0
    assert reciprocal_rank([], eval_fn) == 0.0


def test_mean_reciprocal_rank_calculation():
    """Verify MRR across multiple queries."""
    # Query 1: RR = 1.0 (rank 1)
    # Query 2: RR = 0.5 (rank 2)
    # Query 3: RR = 0.0 (no relevant)
    # Average = (1.0 + 0.5 + 0.0) / 3 = 1.5 / 3 = 0.5
    rr_scores = [1.0, 0.5, 0.0]
    assert mean_reciprocal_rank(rr_scores) == 0.5

    # Empty list
    assert mean_reciprocal_rank([]) == 0.0


def test_evaluation_dataset_structure():
    """Verify dataset integrity, queries, and ground truth definitions."""
    assert len(EVALUATION_DATASET) == 10
    for item in EVALUATION_DATASET:
        assert isinstance(item, EvaluationTestCase)
        assert item.query_id.startswith("eval_")
        assert len(item.question.strip()) > 5
        assert len(item.relevant_chunk_indices) >= 1
        assert len(item.ground_truth_keywords) >= 1


def test_evaluation_runner_execution():
    """Verify evaluation runner executes and returns valid metrics."""
    dense_res, hybrid_res = run_evaluation(k=5)

    assert "precision_at_k" in dense_res
    assert "recall_at_k" in dense_res
    assert "mrr" in dense_res

    assert 0.0 <= dense_res["precision_at_k"] <= 1.0
    assert 0.0 <= dense_res["recall_at_k"] <= 1.0
    assert 0.0 <= dense_res["mrr"] <= 1.0

    assert 0.0 <= hybrid_res["precision_at_k"] <= 1.0
    assert 0.0 <= hybrid_res["recall_at_k"] <= 1.0
    assert 0.0 <= hybrid_res["mrr"] <= 1.0
