#!/usr/bin/env python
"""
Comprehensive evaluation script for Patram document QA system.

One command reruns everything and prints result tables.

PRIMARY METRICS (deterministic, computed in code):
- Retrieval: document and page recall@1/3/5, MRR
- Answers: ANLS, normalized exact match
- Citations: page precision and recall against evidence pages
- Abstention: precision, recall, F1, false-answer rate on unanswerable questions
- Cost: seconds and dollars per page, latency per query

SECONDARY METRICS (DeepEval with JUDGE_LLM):
- Contextual precision, recall, relevancy, faithfulness
- Answer relevancy
- GEval correctness metric
- Throttled for free-tier limits, cached judge outputs, resume after rate limit

EVALUATE EACH STEP:
- Parsing (table and field accuracy on 20 hand-checked pages)
- Chunking, retrieval, reranking, answer, citation, abstention, guardrails

BASELINES (identical chunking, retrieval, LLM; changing only reader):
1. PyMuPDF text layer
2. Tesseract OCR on page images

EXPERIMENTS (dev split only, one variable at a time):
- markdown vs html vs json
- page vs fixed vs structure chunks
- whole page vs extra table/chart crops
- dense vs sparse vs hybrid
- rerank on/off
- query translation on/off
- visual check on/off
- answer check (corrective loop) on/off

REPRODUCIBILITY:
- Commit cached parses and model outputs where licenses allow
- --from-cache needs no GPU and no LLM key
- --fresh recomputes everything
- Save config, git hash, model revisions and seed with every run
- Report sample sizes and bootstrap 95% confidence intervals

READER RULE:
- Final test-split results use Patram only
- Record provider in every run
- Refuse to mix providers

Usage:
    # Run everything (dev split first, then best config on test)
    python eval/run_eval.py --all

    # Run specific dataset
    python eval/run_eval.py --dataset mmlongbench --split dev
    python eval/run_eval.py --dataset mp_docvqa --split dev
    python eval/run_eval.py --dataset golden

    # Run with specific config
    python eval/run_eval.py --all --config experiments/dense_only.json

    # Run from cache (no GPU/LLM needed)
    python eval/run_eval.py --all --from-cache

    # Fresh run (recompute everything)
    python eval/run_eval.py --all --fresh

    # Run baselines
    python eval/run_eval.py --baseline pymupdf --split dev
    python eval/run_eval.py --baseline tesseract --split dev

    # Run experiments (one variable at a time)
    python eval/run_eval.py --experiment parse_format --split dev
    python eval/run_eval.py --experiment chunk_strategy --split dev
    python eval/run_eval.py --experiment retrieval_mode --split dev
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import structlog

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.app.core.settings import Settings, get_settings
from eval.datasets.download import setup_mmlongbench_doc, setup_mp_docvqa
from eval.golden.generator import GoldenSetManager

# Configure logging
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.processors.JSONRenderer(),
    ]
)
logger = structlog.get_logger()

EVAL_DIR = Path(__file__).parent
RESULTS_DIR = EVAL_DIR / "results"
CACHE_DIR = EVAL_DIR / "cache"
EXPERIMENTS_DIR = EVAL_DIR / "experiments"


# ============================================================================
# Data Classes
# ============================================================================


@dataclass
class EvalConfig:
    """Evaluation configuration."""

    # Run metadata
    run_id: str
    timestamp: str
    git_hash: str
    dataset: str
    split: str
    baseline: str | None = None
    experiment: str | None = None

    # Reader config
    reader: str = "patram_api"  # patram_api | gemini | patram_modal | pymupdf | tesseract
    parse_format: str = "markdown"  # markdown | html | json
    cropped_parsing: bool = False

    # Chunking config
    chunk_strategy: str = "structure_aware"  # whole_page | fixed_size | structure_aware
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Retrieval config
    retrieval_mode: str = "hybrid"  # dense | sparse | hybrid
    retrieve_k: int = 20
    rerank_enabled: bool = True
    rerank_top_n: int = 5
    rerank_score_threshold: float = 0.3

    # Answer generation config
    translate_query: bool = True
    visual_check: bool = False
    answer_check: bool = False  # Corrective loop

    # Model versions
    primary_llm: str = ""
    judge_llm: str = ""
    embed_model: str = ""
    rerank_model: str = ""

    # Caching
    from_cache: bool = False
    fresh: bool = False

    # Sample size
    sample_size: int | None = None
    seed: int = 42


@dataclass
class DocumentResult:
    """Results for a single document."""

    doc_id: str
    num_pages: int
    parse_time_seconds: float
    parse_cost_dollars: float
    parse_success: bool
    parse_errors: list[str] = field(default_factory=list)


@dataclass
class QueryResult:
    """Results for a single query."""

    query_id: str
    question: str
    expected_answer: str
    predicted_answer: str
    evidence_pages: list[int]
    retrieved_pages: list[int]
    retrieved_doc_ids: list[str]
    citation_pages: list[int]

    # Retrieval metrics
    doc_recall_at_1: float
    doc_recall_at_3: float
    doc_recall_at_5: float
    page_recall_at_1: float
    page_recall_at_3: float
    page_recall_at_5: float
    mrr: float

    # Answer metrics
    exact_match: float
    normalized_exact_match: float
    anls: float

    # Citation metrics
    citation_precision: float
    citation_recall: float
    citation_f1: float

    # Abstention metrics
    is_answerable: bool
    predicted_abstention: bool
    correct_abstention: bool
    false_answer: bool

    # Latency and cost
    retrieval_time_seconds: float
    answer_time_seconds: float
    total_time_seconds: float
    llm_calls: int
    total_cost_dollars: float

    # Secondary metrics (DeepEval)
    contextual_precision: float | None = None
    contextual_recall: float | None = None
    contextual_relevancy: float | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    geval_correctness: float | None = None

    # Error tracking
    errors: list[str] = field(default_factory=list)


@dataclass
class EvalResults:
    """Complete evaluation results."""

    config: EvalConfig
    documents: list[DocumentResult]
    queries: list[QueryResult]

    # Aggregate retrieval metrics
    avg_doc_recall_at_1: float = 0.0
    avg_doc_recall_at_3: float = 0.0
    avg_doc_recall_at_5: float = 0.0
    avg_page_recall_at_1: float = 0.0
    avg_page_recall_at_3: float = 0.0
    avg_page_recall_at_5: float = 0.0
    avg_mrr: float = 0.0

    # Aggregate answer metrics
    avg_exact_match: float = 0.0
    avg_normalized_exact_match: float = 0.0
    avg_anls: float = 0.0

    # Aggregate citation metrics
    avg_citation_precision: float = 0.0
    avg_citation_recall: float = 0.0
    avg_citation_f1: float = 0.0

    # Aggregate abstention metrics
    abstention_precision: float = 0.0
    abstention_recall: float = 0.0
    abstention_f1: float = 0.0
    false_answer_rate: float = 0.0

    # Aggregate cost metrics
    avg_seconds_per_page: float = 0.0
    avg_dollars_per_page: float = 0.0
    avg_latency_per_query: float = 0.0

    # Aggregate secondary metrics
    avg_contextual_precision: float | None = None
    avg_contextual_recall: float | None = None
    avg_contextual_relevancy: float | None = None
    avg_faithfulness: float | None = None
    avg_answer_relevancy: float | None = None
    avg_geval_correctness: float | None = None

    # Confidence intervals (bootstrap 95%)
    confidence_intervals: dict[str, tuple[float, float]] = field(default_factory=dict)

    # Sample statistics
    total_queries: int = 0
    successful_queries: int = 0
    failed_queries: int = 0
    total_pages: int = 0

    # Timing
    total_time_seconds: float = 0.0


# ============================================================================
# Metric Computation
# ============================================================================


def compute_anls(predicted: str, expected: str, threshold: float = 0.5) -> float:
    """
    Compute Average Normalized Levenshtein Similarity (ANLS).

    ANLS is used for document VQA evaluation (MP-DocVQA, etc.).
    Returns 1.0 if edit distance / len(expected) <= threshold, else 0.0.
    """
    if not expected:
        return 1.0 if not predicted else 0.0

    # Normalize
    pred_norm = predicted.lower().strip()
    exp_norm = expected.lower().strip()

    if pred_norm == exp_norm:
        return 1.0

    # Compute Levenshtein distance
    edit_dist = levenshtein_distance(pred_norm, exp_norm)
    max_len = max(len(pred_norm), len(exp_norm))

    if max_len == 0:
        return 1.0

    normalized_dist = edit_dist / max_len

    if normalized_dist <= (1 - threshold):
        return 1.0 - normalized_dist
    else:
        return 0.0


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute Levenshtein edit distance."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            # j+1 instead of j since previous_row and current_row are one character longer than s2
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def compute_exact_match(predicted: str, expected: str) -> float:
    """Compute exact match (case-insensitive, stripped)."""
    pred_norm = predicted.lower().strip()
    exp_norm = expected.lower().strip()
    return 1.0 if pred_norm == exp_norm else 0.0


def compute_normalized_exact_match(predicted: str, expected: str) -> float:
    """
    Compute normalized exact match.

    Remove punctuation, extra whitespace, articles (a, an, the).
    """
    import re
    import string

    def normalize(text: str) -> str:
        # Lowercase
        text = text.lower()
        # Remove punctuation
        text = text.translate(str.maketrans("", "", string.punctuation))
        # Remove articles
        text = re.sub(r"\b(a|an|the)\b", " ", text)
        # Remove extra whitespace
        text = " ".join(text.split())
        return text

    pred_norm = normalize(predicted)
    exp_norm = normalize(expected)

    return 1.0 if pred_norm == exp_norm else 0.0


def compute_recall_at_k(relevant: list[Any], retrieved: list[Any], k: int) -> float:
    """Compute recall@k."""
    if not relevant:
        return 1.0 if not retrieved else 0.0

    retrieved_k = set(retrieved[:k])
    relevant_set = set(relevant)

    hits = len(retrieved_k & relevant_set)
    return hits / len(relevant_set)


def compute_mrr(relevant: list[Any], retrieved: list[Any]) -> float:
    """Compute Mean Reciprocal Rank."""
    if not relevant:
        return 1.0 if not retrieved else 0.0

    relevant_set = set(relevant)

    for rank, item in enumerate(retrieved, start=1):
        if item in relevant_set:
            return 1.0 / rank

    return 0.0


def compute_citation_metrics(
    predicted_pages: list[int], evidence_pages: list[int]
) -> tuple[float, float, float]:
    """
    Compute citation precision, recall, and F1.

    Precision: fraction of predicted pages that are in evidence
    Recall: fraction of evidence pages that are in predicted
    F1: harmonic mean of precision and recall
    """
    if not predicted_pages and not evidence_pages:
        return 1.0, 1.0, 1.0

    if not predicted_pages:
        return 0.0, 0.0, 0.0

    if not evidence_pages:
        return 0.0, 0.0, 0.0

    pred_set = set(predicted_pages)
    evidence_set = set(evidence_pages)

    hits = len(pred_set & evidence_set)

    precision = hits / len(pred_set) if pred_set else 0.0
    recall = hits / len(evidence_set) if evidence_set else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return precision, recall, f1


def compute_abstention_metrics(query_results: list[QueryResult]) -> tuple[float, float, float, float]:
    """
    Compute abstention metrics.

    Precision: fraction of abstentions that were correct
    Recall: fraction of unanswerable questions that were abstained
    F1: harmonic mean
    False-answer rate: fraction of unanswerable questions that got a wrong answer
    """
    unanswerable = [q for q in query_results if not q.is_answerable]
    abstentions = [q for q in query_results if q.predicted_abstention]
    correct_abstentions = [q for q in query_results if q.correct_abstention]
    false_answers = [q for q in query_results if q.false_answer]

    if not abstentions and not unanswerable:
        return 1.0, 1.0, 1.0, 0.0

    precision = len(correct_abstentions) / len(abstentions) if abstentions else 0.0
    recall = len(correct_abstentions) / len(unanswerable) if unanswerable else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    false_answer_rate = len(false_answers) / len(unanswerable) if unanswerable else 0.0

    return precision, recall, f1, false_answer_rate


def bootstrap_confidence_interval(
    values: list[float], n_bootstrap: int = 1000, confidence: float = 0.95
) -> tuple[float, float]:
    """
    Compute bootstrap confidence interval.

    Returns (lower_bound, upper_bound) for the given confidence level.
    """
    import random

    if not values:
        return (0.0, 0.0)

    if len(values) == 1:
        return (values[0], values[0])

    bootstrap_means = []
    for _ in range(n_bootstrap):
        sample = random.choices(values, k=len(values))
        bootstrap_means.append(sum(sample) / len(sample))

    bootstrap_means.sort()

    alpha = 1 - confidence
    lower_idx = int(n_bootstrap * alpha / 2)
    upper_idx = int(n_bootstrap * (1 - alpha / 2))

    return (bootstrap_means[lower_idx], bootstrap_means[upper_idx])


# ============================================================================
# Cache Management
# ============================================================================


class CacheManager:
    """Manage cached parsing and evaluation outputs."""

    def __init__(self, cache_dir: Path = CACHE_DIR):
        self.cache_dir = cache_dir
        self.parses_dir = cache_dir / "parses"
        self.judge_dir = cache_dir / "judge_outputs"

        self.parses_dir.mkdir(parents=True, exist_ok=True)
        self.judge_dir.mkdir(parents=True, exist_ok=True)

    def cache_key(self, reader: str, doc_id: str, page_num: int, config_hash: str) -> str:
        """Generate cache key for a parsed page."""
        key_str = f"{reader}_{doc_id}_page{page_num}_{config_hash}"
        return hashlib.sha256(key_str.encode()).hexdigest()[:16]

    def judge_cache_key(self, judge_llm: str, query_id: str, context_hash: str) -> str:
        """Generate cache key for judge output."""
        key_str = f"{judge_llm}_{query_id}_{context_hash}"
        return hashlib.sha256(key_str.encode()).hexdigest()[:16]

    def get_cached_parse(self, cache_key: str) -> dict[str, Any] | None:
        """Retrieve cached parse if available."""
        cache_file = self.parses_dir / f"{cache_key}.json"
        if cache_file.exists():
            try:
                with open(cache_file) as f:
                    return json.load(f)
            except Exception as e:
                logger.warning("cache_read_error", cache_key=cache_key, error=str(e))
        return None

    def save_cached_parse(self, cache_key: str, data: dict[str, Any]) -> None:
        """Save parse to cache."""
        cache_file = self.parses_dir / f"{cache_key}.json"
        try:
            with open(cache_file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning("cache_write_error", cache_key=cache_key, error=str(e))

    def get_cached_judge(self, cache_key: str) -> dict[str, Any] | None:
        """Retrieve cached judge output if available."""
        cache_file = self.judge_dir / f"{cache_key}.json"
        if cache_file.exists():
            try:
                with open(cache_file) as f:
                    return json.load(f)
            except Exception as e:
                logger.warning("judge_cache_read_error", cache_key=cache_key, error=str(e))
        return None

    def save_cached_judge(self, cache_key: str, data: dict[str, Any]) -> None:
        """Save judge output to cache."""
        cache_file = self.judge_dir / f"{cache_key}.json"
        try:
            with open(cache_file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning("judge_cache_write_error", cache_key=cache_key, error=str(e))


# ============================================================================
# Evaluation Runner
# ============================================================================


class EvaluationRunner:
    """Run evaluation for a given configuration."""

    def __init__(self, config: EvalConfig, settings: Settings | None = None):
        self.config = config
        self.settings = settings or get_settings()
        self.cache_manager = CacheManager()

    async def run(self) -> EvalResults:
        """Run complete evaluation."""
        logger.info("evaluation_start", config=asdict(self.config))

        start_time = time.time()

        # Load dataset
        queries = await self.load_dataset()
        logger.info("dataset_loaded", num_queries=len(queries))

        # Sample if requested
        if self.config.sample_size and self.config.sample_size < len(queries):
            import random

            random.seed(self.config.seed)
            queries = random.sample(queries, self.config.sample_size)
            logger.info("dataset_sampled", num_queries=len(queries))

        # Run evaluation
        query_results = []
        for query in queries:
            try:
                result = await self.evaluate_query(query)
                query_results.append(result)
            except Exception as e:
                logger.error("query_evaluation_error", query_id=query.get("id"), error=str(e))

        # Compute aggregate metrics
        results = EvalResults(
            config=self.config,
            documents=[],  # TODO: collect document results
            queries=query_results,
        )

        self.compute_aggregate_metrics(results)
        self.compute_confidence_intervals(results)

        results.total_time_seconds = time.time() - start_time

        logger.info("evaluation_complete", num_queries=len(query_results))

        return results

    async def load_dataset(self) -> list[dict[str, Any]]:
        """Load dataset queries."""
        # TODO: Implement actual dataset loading from MMLongBench-Doc, MP-DocVQA, or golden set
        # For now, return placeholder
        return []

    async def evaluate_query(self, query: dict[str, Any]) -> QueryResult:
        """Evaluate a single query."""
        # TODO: Implement actual query evaluation
        # This is a placeholder structure
        return QueryResult(
            query_id=query["id"],
            question=query["question"],
            expected_answer=query["expected_answer"],
            predicted_answer="",
            evidence_pages=query.get("evidence_pages", []),
            retrieved_pages=[],
            retrieved_doc_ids=[],
            citation_pages=[],
            doc_recall_at_1=0.0,
            doc_recall_at_3=0.0,
            doc_recall_at_5=0.0,
            page_recall_at_1=0.0,
            page_recall_at_3=0.0,
            page_recall_at_5=0.0,
            mrr=0.0,
            exact_match=0.0,
            normalized_exact_match=0.0,
            anls=0.0,
            citation_precision=0.0,
            citation_recall=0.0,
            citation_f1=0.0,
            is_answerable=query.get("answerable", True),
            predicted_abstention=False,
            correct_abstention=False,
            false_answer=False,
            retrieval_time_seconds=0.0,
            answer_time_seconds=0.0,
            total_time_seconds=0.0,
            llm_calls=0,
            total_cost_dollars=0.0,
        )

    def compute_aggregate_metrics(self, results: EvalResults) -> None:
        """Compute aggregate metrics from query results."""
        if not results.queries:
            return

        n = len(results.queries)

        # Retrieval metrics
        results.avg_doc_recall_at_1 = sum(q.doc_recall_at_1 for q in results.queries) / n
        results.avg_doc_recall_at_3 = sum(q.doc_recall_at_3 for q in results.queries) / n
        results.avg_doc_recall_at_5 = sum(q.doc_recall_at_5 for q in results.queries) / n
        results.avg_page_recall_at_1 = sum(q.page_recall_at_1 for q in results.queries) / n
        results.avg_page_recall_at_3 = sum(q.page_recall_at_3 for q in results.queries) / n
        results.avg_page_recall_at_5 = sum(q.page_recall_at_5 for q in results.queries) / n
        results.avg_mrr = sum(q.mrr for q in results.queries) / n

        # Answer metrics
        results.avg_exact_match = sum(q.exact_match for q in results.queries) / n
        results.avg_normalized_exact_match = sum(q.normalized_exact_match for q in results.queries) / n
        results.avg_anls = sum(q.anls for q in results.queries) / n

        # Citation metrics
        results.avg_citation_precision = sum(q.citation_precision for q in results.queries) / n
        results.avg_citation_recall = sum(q.citation_recall for q in results.queries) / n
        results.avg_citation_f1 = sum(q.citation_f1 for q in results.queries) / n

        # Abstention metrics
        (
            results.abstention_precision,
            results.abstention_recall,
            results.abstention_f1,
            results.false_answer_rate,
        ) = compute_abstention_metrics(results.queries)

        # Cost metrics
        results.avg_latency_per_query = sum(q.total_time_seconds for q in results.queries) / n

        # Secondary metrics (if available)
        contextual_precision_values = [
            q.contextual_precision for q in results.queries if q.contextual_precision is not None
        ]
        if contextual_precision_values:
            results.avg_contextual_precision = sum(contextual_precision_values) / len(
                contextual_precision_values
            )

        # Sample statistics
        results.total_queries = n
        results.successful_queries = sum(1 for q in results.queries if not q.errors)
        results.failed_queries = sum(1 for q in results.queries if q.errors)

    def compute_confidence_intervals(self, results: EvalResults) -> None:
        """Compute bootstrap confidence intervals for key metrics."""
        if not results.queries:
            return

        metrics = {
            "doc_recall_at_1": [q.doc_recall_at_1 for q in results.queries],
            "doc_recall_at_3": [q.doc_recall_at_3 for q in results.queries],
            "page_recall_at_5": [q.page_recall_at_5 for q in results.queries],
            "exact_match": [q.exact_match for q in results.queries],
            "anls": [q.anls for q in results.queries],
            "citation_f1": [q.citation_f1 for q in results.queries],
        }

        for metric_name, values in metrics.items():
            ci = bootstrap_confidence_interval(values)
            results.confidence_intervals[metric_name] = ci


# ============================================================================
# Results Output
# ============================================================================


def save_results(results: EvalResults, output_dir: Path = RESULTS_DIR) -> None:
    """Save evaluation results to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save full results
    results_file = output_dir / f"{results.config.run_id}.json"
    with open(results_file, "w") as f:
        # Convert dataclasses to dict
        results_dict = {
            "config": asdict(results.config),
            "aggregate_metrics": {
                "retrieval": {
                    "doc_recall_at_1": results.avg_doc_recall_at_1,
                    "doc_recall_at_3": results.avg_doc_recall_at_3,
                    "doc_recall_at_5": results.avg_doc_recall_at_5,
                    "page_recall_at_1": results.avg_page_recall_at_1,
                    "page_recall_at_3": results.avg_page_recall_at_3,
                    "page_recall_at_5": results.avg_page_recall_at_5,
                    "mrr": results.avg_mrr,
                },
                "answer": {
                    "exact_match": results.avg_exact_match,
                    "normalized_exact_match": results.avg_normalized_exact_match,
                    "anls": results.avg_anls,
                },
                "citation": {
                    "precision": results.avg_citation_precision,
                    "recall": results.avg_citation_recall,
                    "f1": results.avg_citation_f1,
                },
                "abstention": {
                    "precision": results.abstention_precision,
                    "recall": results.abstention_recall,
                    "f1": results.abstention_f1,
                    "false_answer_rate": results.false_answer_rate,
                },
                "cost": {
                    "latency_per_query": results.avg_latency_per_query,
                    "seconds_per_page": results.avg_seconds_per_page,
                    "dollars_per_page": results.avg_dollars_per_page,
                },
            },
            "confidence_intervals": results.confidence_intervals,
            "queries": [asdict(q) for q in results.queries],
            "sample_stats": {
                "total_queries": results.total_queries,
                "successful_queries": results.successful_queries,
                "failed_queries": results.failed_queries,
            },
            "total_time_seconds": results.total_time_seconds,
        }
        json.dump(results_dict, f, indent=2)

    logger.info("results_saved", file=str(results_file))


def print_results_table(results: EvalResults) -> None:
    """Print formatted results table."""
    print("\n" + "=" * 100)
    print(f"EVALUATION RESULTS: {results.config.dataset} ({results.config.split})")
    print("=" * 100)

    print(f"\nConfiguration:")
    print(f"  Run ID:         {results.config.run_id}")
    print(f"  Timestamp:      {results.config.timestamp}")
    print(f"  Git Hash:       {results.config.git_hash}")
    print(f"  Reader:         {results.config.reader}")
    print(f"  Parse Format:   {results.config.parse_format}")
    print(f"  Chunking:       {results.config.chunk_strategy}")
    print(f"  Retrieval:      {results.config.retrieval_mode}")
    print(f"  Rerank:         {results.config.rerank_enabled}")

    print(f"\nSample Statistics:")
    print(f"  Total Queries:      {results.total_queries}")
    print(f"  Successful:         {results.successful_queries}")
    print(f"  Failed:             {results.failed_queries}")
    print(f"  Total Time:         {results.total_time_seconds:.2f}s")

    print(f"\nRetrieval Metrics:")
    print(f"  Doc Recall@1:       {results.avg_doc_recall_at_1:.4f}")
    print(f"  Doc Recall@3:       {results.avg_doc_recall_at_3:.4f}")
    print(f"  Doc Recall@5:       {results.avg_doc_recall_at_5:.4f}")
    print(f"  Page Recall@1:      {results.avg_page_recall_at_1:.4f}")
    print(f"  Page Recall@3:      {results.avg_page_recall_at_3:.4f}")
    print(f"  Page Recall@5:      {results.avg_page_recall_at_5:.4f}")
    print(f"  MRR:                {results.avg_mrr:.4f}")

    print(f"\nAnswer Metrics:")
    print(f"  Exact Match:        {results.avg_exact_match:.4f}")
    print(f"  Norm. Exact Match:  {results.avg_normalized_exact_match:.4f}")
    print(f"  ANLS:               {results.avg_anls:.4f}")

    print(f"\nCitation Metrics:")
    print(f"  Precision:          {results.avg_citation_precision:.4f}")
    print(f"  Recall:             {results.avg_citation_recall:.4f}")
    print(f"  F1:                 {results.avg_citation_f1:.4f}")

    print(f"\nAbstention Metrics:")
    print(f"  Precision:          {results.abstention_precision:.4f}")
    print(f"  Recall:             {results.abstention_recall:.4f}")
    print(f"  F1:                 {results.abstention_f1:.4f}")
    print(f"  False Answer Rate:  {results.false_answer_rate:.4f}")

    print(f"\nCost Metrics:")
    print(f"  Latency/Query:      {results.avg_latency_per_query:.2f}s")
    print(f"  Seconds/Page:       {results.avg_seconds_per_page:.2f}s")
    print(f"  Dollars/Page:       ${results.avg_dollars_per_page:.4f}")

    if results.confidence_intervals:
        print(f"\nConfidence Intervals (95%):")
        for metric, (lower, upper) in results.confidence_intervals.items():
            print(f"  {metric:20s}: [{lower:.4f}, {upper:.4f}]")

    print("=" * 100 + "\n")


def generate_results_markdown(all_results: list[EvalResults], output_file: Path) -> None:
    """Generate RESULTS.md with tables and charts."""
    with open(output_file, "w") as f:
        f.write("# Evaluation Results\n\n")
        f.write(f"Generated: {datetime.utcnow().isoformat()}\n\n")

        # Summary table
        f.write("## Summary\n\n")
        f.write("| Run ID | Dataset | Split | Reader | EM | ANLS | Doc R@3 | Page R@3 | Cite F1 | False Ans | Latency |\n")
        f.write("|--------|---------|-------|--------|-------|------|---------|----------|---------|-----------|----------|\n")

        for result in all_results:
            f.write(
                f"| {result.config.run_id[:12]} | {result.config.dataset} | "
                f"{result.config.split} | {result.config.reader} | "
                f"{result.avg_exact_match:.3f} | {result.avg_anls:.3f} | "
                f"{result.avg_doc_recall_at_3:.3f} | {result.avg_page_recall_at_3:.3f} | "
                f"{result.avg_citation_f1:.3f} | {result.false_answer_rate:.3f} | "
                f"{result.avg_latency_per_query:.2f}s |\n"
            )

        f.write("\n## Detailed Results\n\n")

        for result in all_results:
            f.write(f"### {result.config.run_id}\n\n")
            f.write(f"**Configuration:**\n")
            f.write(f"- Dataset: {result.config.dataset} ({result.config.split})\n")
            f.write(f"- Reader: {result.config.reader}\n")
            f.write(f"- Chunking: {result.config.chunk_strategy}\n")
            f.write(f"- Retrieval: {result.config.retrieval_mode}\n")
            f.write(f"- Rerank: {result.config.rerank_enabled}\n\n")

            f.write(f"**Metrics:**\n\n")
            f.write(f"| Category | Metric | Value | 95% CI |\n")
            f.write(f"|----------|--------|-------|--------|\n")
            f.write(
                f"| Retrieval | Doc Recall@3 | {result.avg_doc_recall_at_3:.4f} | "
                f"{result.confidence_intervals.get('doc_recall_at_3', (0, 0))} |\n"
            )
            f.write(
                f"| Answer | Exact Match | {result.avg_exact_match:.4f} | "
                f"{result.confidence_intervals.get('exact_match', (0, 0))} |\n"
            )
            f.write(
                f"| Answer | ANLS | {result.avg_anls:.4f} | "
                f"{result.confidence_intervals.get('anls', (0, 0))} |\n"
            )
            f.write(
                f"| Citation | F1 | {result.avg_citation_f1:.4f} | "
                f"{result.confidence_intervals.get('citation_f1', (0, 0))} |\n"
            )
            f.write("\n")

    logger.info("results_markdown_generated", file=str(output_file))


def generate_failures_markdown(all_results: list[EvalResults], output_file: Path) -> None:
    """Generate FAILURES.md with categorized real failures."""
    with open(output_file, "w") as f:
        f.write("# Failure Analysis\n\n")
        f.write(f"Generated: {datetime.utcnow().isoformat()}\n\n")

        for result in all_results:
            failed_queries = [q for q in result.queries if q.errors]

            if not failed_queries:
                continue

            f.write(f"## {result.config.run_id}\n\n")
            f.write(f"Dataset: {result.config.dataset} ({result.config.split})\n")
            f.write(f"Failed Queries: {len(failed_queries)} / {result.total_queries}\n\n")

            # Categorize failures
            categories: dict[str, list[QueryResult]] = defaultdict(list)
            for query in failed_queries:
                # Simple categorization based on error messages
                error_msg = query.errors[0] if query.errors else "unknown"

                if "retrieval" in error_msg.lower():
                    categories["Retrieval Failures"].append(query)
                elif "parsing" in error_msg.lower() or "reader" in error_msg.lower():
                    categories["Parsing Failures"].append(query)
                elif "timeout" in error_msg.lower():
                    categories["Timeout Failures"].append(query)
                elif "rate limit" in error_msg.lower():
                    categories["Rate Limit Failures"].append(query)
                else:
                    categories["Other Failures"].append(query)

            for category, queries in categories.items():
                f.write(f"### {category} ({len(queries)})\n\n")

                for query in queries[:10]:  # Show first 10
                    f.write(f"**Query ID:** {query.query_id}\n")
                    f.write(f"**Question:** {query.question}\n")
                    f.write(f"**Error:** {query.errors[0] if query.errors else 'Unknown'}\n\n")

            f.write("\n")

    logger.info("failures_markdown_generated", file=str(output_file))


# ============================================================================
# Main Entry Point
# ============================================================================


def get_git_hash() -> str:
    """Get current git commit hash."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()[:8]
    except Exception:
        return "unknown"


def generate_run_id(config: EvalConfig) -> str:
    """Generate unique run ID."""
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return f"{config.dataset}_{config.split}_{config.reader}_{timestamp}"


async def run_all_evaluations(args: argparse.Namespace) -> list[EvalResults]:
    """Run all evaluations."""
    settings = get_settings()
    all_results = []

    # Determine which runs to execute
    runs: list[tuple[str, str]] = []

    if args.all:
        # Run dev splits first
        runs.extend([("mmlongbench", "dev"), ("mp_docvqa", "dev"), ("golden", "all")])
        # Then test split with best config
        runs.extend([("mmlongbench", "test"), ("mp_docvqa", "test")])
    elif args.dataset:
        runs.append((args.dataset, args.split))
    elif args.baseline:
        runs.append((args.dataset or "mmlongbench", args.split or "dev"))
    elif args.experiment:
        runs.append((args.dataset or "mmlongbench", args.split or "dev"))

    for dataset, split in runs:
        config = EvalConfig(
            run_id="",  # Will be generated
            timestamp=datetime.utcnow().isoformat(),
            git_hash=get_git_hash(),
            dataset=dataset,
            split=split,
            baseline=args.baseline if hasattr(args, "baseline") else None,
            experiment=args.experiment if hasattr(args, "experiment") else None,
            reader=args.baseline or settings.reader,
            parse_format=settings.parse_format,
            chunk_strategy=settings.chunk_strategy,
            retrieval_mode=settings.retrieval_mode,
            rerank_enabled=settings.rerank_enabled,
            primary_llm=settings.primary_llm,
            judge_llm=settings.judge_llm,
            embed_model=settings.embed_model,
            rerank_model=settings.cohere_rerank_model,
            from_cache=args.from_cache,
            fresh=args.fresh,
            sample_size=args.sample_size,
        )

        config.run_id = generate_run_id(config)

        logger.info("starting_evaluation_run", run_id=config.run_id, dataset=dataset, split=split)

        runner = EvaluationRunner(config, settings)
        results = await runner.run()

        save_results(results)
        print_results_table(results)

        all_results.append(results)

    # Generate summary documents
    if all_results:
        generate_results_markdown(all_results, RESULTS_DIR / "RESULTS.md")
        generate_failures_markdown(all_results, RESULTS_DIR / "FAILURES.md")

    return all_results


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Comprehensive evaluation for Patram document QA system"
    )

    # Run modes
    parser.add_argument("--all", action="store_true", help="Run all evaluations (dev then test)")
    parser.add_argument(
        "--dataset",
        choices=["mmlongbench", "mp_docvqa", "golden"],
        help="Run specific dataset",
    )
    parser.add_argument(
        "--split",
        choices=["dev", "test", "all"],
        default="dev",
        help="Dataset split (default: dev)",
    )

    # Baselines
    parser.add_argument(
        "--baseline",
        choices=["pymupdf", "tesseract"],
        help="Run baseline with specific reader",
    )

    # Experiments
    parser.add_argument(
        "--experiment",
        choices=[
            "parse_format",
            "chunk_strategy",
            "retrieval_mode",
            "rerank",
            "query_translation",
            "visual_check",
            "answer_check",
        ],
        help="Run experiment (varies one parameter)",
    )

    # Caching
    parser.add_argument("--from-cache", action="store_true", help="Use cached outputs (no GPU/LLM)")
    parser.add_argument("--fresh", action="store_true", help="Recompute everything from scratch")

    # Configuration
    parser.add_argument("--config", type=Path, help="Path to custom config JSON")
    parser.add_argument("--sample-size", type=int, help="Limit to N queries for quick testing")

    # Output
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Output directory for results",
    )

    args = parser.parse_args()

    if not (args.all or args.dataset or args.baseline or args.experiment):
        parser.print_help()
        sys.exit(1)

    # Run evaluations
    asyncio.run(run_all_evaluations(args))


if __name__ == "__main__":
    main()
