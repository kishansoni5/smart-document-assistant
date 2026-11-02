"""Evaluation dataset for Smart Document Assistant RAG retrieval evaluation.

Contains 10 manually verifiable test questions with ground-truth chunk indices
and textual evidence criteria.
"""

from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class EvaluationTestCase:
    """Represents a single evaluation test case."""
    query_id: str
    question: str
    target_filename: str
    relevant_chunk_indices: list[int]
    ground_truth_keywords: list[str]
    description: str


# 10 Manually verifiable evaluation questions mapped to the ingested documents
EVALUATION_DATASET: list[EvaluationTestCase] = [
    EvaluationTestCase(
        query_id="eval_01",
        question="What is Kishan Soni's contact email address and phone number?",
        target_filename="Kishan Soni - Backend Developer Resume.pdf",
        relevant_chunk_indices=[0],
        ground_truth_keywords=["kiishansonii@gmail.com", "+91-9023659916"],
        description="Extract contact details from header chunk",
    ),
    EvaluationTestCase(
        query_id="eval_02",
        question="Where was the Dockerized application deployed on AWS and with what networking?",
        target_filename="Kishan Soni - Backend Developer Resume.pdf",
        relevant_chunk_indices=[2],
        ground_truth_keywords=["AWS EC2", "Security Groups", "Elastic IP"],
        description="Verify AWS EC2 deployment and networking components",
    ),
    EvaluationTestCase(
        query_id="eval_03",
        question="Which developer tools, version control, and IDEs does Kishan use?",
        target_filename="Kishan Soni - Backend Developer Resume.pdf",
        relevant_chunk_indices=[1],
        ground_truth_keywords=["Git", "GitHub", "Maven", "Postman", "VS Code"],
        description="Verify developer tools and development environments",
    ),
    EvaluationTestCase(
        query_id="eval_04",
        question="What reverse proxy server was configured for the web application deployment?",
        target_filename="Kishan Soni - Backend Developer Resume.pdf",
        relevant_chunk_indices=[2],
        ground_truth_keywords=["Nginx", "reverse proxy"],
        description="Verify web server and reverse proxy configuration",
    ),
    EvaluationTestCase(
        query_id="eval_05",
        question="What core computer science fundamentals and subjects are highlighted?",
        target_filename="Kishan Soni - Backend Developer Resume.pdf",
        relevant_chunk_indices=[1],
        ground_truth_keywords=["Data Structures & Algorithms", "OOP", "DBMS"],
        description="Verify core computer science foundation topics",
    ),
    EvaluationTestCase(
        query_id="eval_06",
        question="What cloud hosting provider and compute instance type were utilized?",
        target_filename="Kishan Soni - Backend Developer Resume.pdf",
        relevant_chunk_indices=[2],
        ground_truth_keywords=["AWS", "EC2", "Dockerized"],
        description="Verify cloud infrastructure provider and compute instance",
    ),
    EvaluationTestCase(
        query_id="eval_07",
        question="What are Kishan Soni's professional social profile links?",
        target_filename="Kishan Soni - Backend Developer Resume.pdf",
        relevant_chunk_indices=[0],
        ground_truth_keywords=["LinkedIn", "GitHub"],
        description="Verify professional profile links in contact block",
    ),
    EvaluationTestCase(
        query_id="eval_08",
        question="Which Java build and dependency management tool is listed in the technical stack?",
        target_filename="Kishan Soni - Backend Developer Resume.pdf",
        relevant_chunk_indices=[1],
        ground_truth_keywords=["Maven"],
        description="Verify Java dependency management and build tool",
    ),
    EvaluationTestCase(
        query_id="eval_09",
        question="How were security and public static IP addressing configured on AWS?",
        target_filename="Kishan Soni - Backend Developer Resume.pdf",
        relevant_chunk_indices=[2],
        ground_truth_keywords=["Security Groups", "Elastic IP"],
        description="Verify AWS security configuration and Elastic IP assignment",
    ),
    EvaluationTestCase(
        query_id="eval_10",
        question="What is Kishan Soni's overall professional role and summary of engineering expertise?",
        target_filename="Kishan Soni - Backend Developer Resume.pdf",
        relevant_chunk_indices=[0],
        ground_truth_keywords=["PROFESSIONAL", "Backend Developer", "Kishan Soni"],
        description="Verify role summary and engineering background",
    ),
]
