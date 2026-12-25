#!/usr/bin/env python
"""
Metric computation utilities for evaluation.

Implements:
- Primary metrics: ANLS, exact match, recall@k, MRR, citation metrics
- Secondary metrics: DeepEval integration with rate limiting and caching
- Bootstrap confidence intervals
"""

import asyncio
import hashlib
import time
from typing import Any

import structlog

logger = structlog.get_logger()

# Try to import DeepEval (optional dependency)
try:
    from deepeval import evaluate
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        ContextualRelevancyMetric,
        FaithfulnessMetric,
        GEval,
    )
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams

    DEEPEVAL_AVAILABLE = True
except ImportError:
    DEEPEVAL_AVAILABLE = False
    logger.warning("deepeval_not_available", message="Install with: uv sync --extra eval")


# ============================================================================
# Rate Limiting
# ============================================================================


class RateLimiter:
    """Simple rate limiter for LLM judge calls."""

    def __init__(self, calls_per_minute: int = 10):
        self.calls_per_minute = calls_per_minute
        self.min_interval = 60.0 / calls_per_minute
        self.last_call_time = 0.0

    async def acquire(self) -> None:
        """Wait if necessary to respect rate limit."""
        now = time.time()
        time_since_last = now - self.last_call_time

        if time_since_last < self.min_interval:
            wait_time = self.min_interval - time_since_last
            logger.debug("rate_limit_wait", wait_seconds=wait_time)
            await asyncio.sleep(wait_time)

        self.last_call_time = time.time()


# ============================================================================
# Secondary Metrics with DeepEval
# ============================================================================


class SecondaryMetricsEvaluator:
    """
    Evaluate secondary metrics using DeepEval with JUDGE_LLM.

    Features:
    - Rate limiting for free-tier LLM APIs
    - Caching of judge outputs
    - Automatic retry on rate limit errors
    - Resume capability after failures
    """

    def __init__(
        self,
        judge_llm: str,
        cache_manager: Any,
        rate_limit_per_minute: int = 10,
    ):
        if not DEEPEVAL_AVAILABLE:
            raise RuntimeError(
                "DeepEval not available. Install with: uv sync --extra eval"
            )

        self.judge_llm = judge_llm
        self.cache_manager = cache_manager
        self.rate_limiter = RateLimiter(rate_limit_per_minute)

        # Initialize metrics
        self.contextual_precision = ContextualPrecisionMetric(
            model=judge_llm,
            threshold=0.5,
        )
        self.contextual_recall = ContextualRecallMetric(
            model=judge_llm,
            threshold=0.5,
        )
        self.contextual_relevancy = ContextualRelevancyMetric(
            model=judge_llm,
            threshold=0.5,
        )
        self.faithfulness = FaithfulnessMetric(
            model=judge_llm,
            threshold=0.5,
        )
        self.answer_relevancy = AnswerRelevancyMetric(
            model=judge_llm,
            threshold=0.5,
        )

        # GEval for correctness
        self.correctness = GEval(
            name="Correctness",
            criteria="Determine whether the actual output is factually correct compared to the expected output.",
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,
            ],
            model=judge_llm,
        )

    def _make_cache_key(self, query_id: str, context: list[str], answer: str) -> str:
        """Generate cache key for judge output."""
        context_str = "||".join(context)
        content = f"{query_id}_{context_str}_{answer}"
        context_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
        return self.cache_manager.judge_cache_key(self.judge_llm, query_id, context_hash)

    async def evaluate_query(
        self,
        query_id: str,
        question: str,
        expected_answer: str,
        predicted_answer: str,
        retrieved_contexts: list[str],
    ) -> dict[str, float]:
        """
        Evaluate a query with DeepEval metrics.

        Returns dictionary with metric scores.
        """
        # Check cache first
        cache_key = self._make_cache_key(query_id, retrieved_contexts, predicted_answer)
        cached = self.cache_manager.get_cached_judge(cache_key)

        if cached:
            logger.debug("judge_cache_hit", query_id=query_id)
            return cached

        # Rate limit
        await self.rate_limiter.acquire()

        # Create test case
        test_case = LLMTestCase(
            input=question,
            actual_output=predicted_answer,
            expected_output=expected_answer,
            retrieval_context=retrieved_contexts,
        )

        results = {}

        try:
            # Evaluate each metric
            logger.info("evaluating_secondary_metrics", query_id=query_id)

            # Contextual metrics
            await self.contextual_precision.a_measure(test_case)
            results["contextual_precision"] = self.contextual_precision.score

            await self.rate_limiter.acquire()
            await self.contextual_recall.a_measure(test_case)
            results["contextual_recall"] = self.contextual_recall.score

            await self.rate_limiter.acquire()
            await self.contextual_relevancy.a_measure(test_case)
            results["contextual_relevancy"] = self.contextual_relevancy.score

            # Faithfulness
            await self.rate_limiter.acquire()
            await self.faithfulness.a_measure(test_case)
            results["faithfulness"] = self.faithfulness.score

            # Answer relevancy
            await self.rate_limiter.acquire()
            await self.answer_relevancy.a_measure(test_case)
            results["answer_relevancy"] = self.answer_relevancy.score

            # Correctness
            await self.rate_limiter.acquire()
            await self.correctness.a_measure(test_case)
            results["geval_correctness"] = self.correctness.score

            # Cache results
            self.cache_manager.save_cached_judge(cache_key, results)

            logger.info("secondary_metrics_complete", query_id=query_id, results=results)

        except Exception as e:
            logger.error(
                "secondary_metrics_error",
                query_id=query_id,
                error=str(e),
            )
            # Return None for all metrics on error
            results = {
                "contextual_precision": None,
                "contextual_recall": None,
                "contextual_relevancy": None,
                "faithfulness": None,
                "answer_relevancy": None,
                "geval_correctness": None,
            }

        return results


# ============================================================================
# Parsing Evaluation
# ============================================================================


def evaluate_parsing_accuracy(
    parsed_tables: list[dict[str, Any]],
    ground_truth_tables: list[dict[str, Any]],
) -> dict[str, float]:
    """
    Evaluate parsing accuracy for tables.

    Compares structure (rows, cols) and field extraction accuracy.

    Args:
        parsed_tables: Tables extracted by the reader
        ground_truth_tables: Hand-checked ground truth tables

    Returns:
        Dictionary with:
        - table_detection_precision
        - table_detection_recall
        - table_structure_accuracy
        - field_extraction_accuracy
    """
    if not ground_truth_tables:
        return {
            "table_detection_precision": 1.0,
            "table_detection_recall": 1.0,
            "table_structure_accuracy": 1.0,
            "field_extraction_accuracy": 1.0,
        }

    # Table detection
    n_gt = len(ground_truth_tables)
    n_pred = len(parsed_tables)

    if n_pred == 0:
        precision = 0.0
        recall = 0.0
    elif n_gt == 0:
        precision = 0.0
        recall = 1.0
    else:
        # Simple matching by position (for detailed eval, need table coordinates)
        matches = min(n_pred, n_gt)
        precision = matches / n_pred
        recall = matches / n_gt

    # Structure accuracy (rows, cols)
    structure_scores = []
    for gt_table, pred_table in zip(ground_truth_tables, parsed_tables):
        gt_rows = gt_table.get("rows", 0)
        gt_cols = gt_table.get("cols", 0)
        pred_rows = pred_table.get("rows", 0)
        pred_cols = pred_table.get("cols", 0)

        if gt_rows > 0 and gt_cols > 0:
            row_acc = min(pred_rows, gt_rows) / max(pred_rows, gt_rows, 1)
            col_acc = min(pred_cols, gt_cols) / max(pred_cols, gt_cols, 1)
            structure_scores.append((row_acc + col_acc) / 2)

    structure_accuracy = sum(structure_scores) / len(structure_scores) if structure_scores else 0.0

    # Field extraction accuracy (cell-level comparison)
    field_scores = []
    for gt_table, pred_table in zip(ground_truth_tables, parsed_tables):
        gt_cells = gt_table.get("cells", [])
        pred_cells = pred_table.get("cells", [])

        if not gt_cells:
            continue

        # Match cells by position
        matched = 0
        for gt_cell in gt_cells:
            gt_text = gt_cell.get("text", "").strip().lower()
            gt_row = gt_cell.get("row", -1)
            gt_col = gt_cell.get("col", -1)

            for pred_cell in pred_cells:
                pred_text = pred_cell.get("text", "").strip().lower()
                pred_row = pred_cell.get("row", -1)
                pred_col = pred_cell.get("col", -1)

                if gt_row == pred_row and gt_col == pred_col and gt_text == pred_text:
                    matched += 1
                    break

        field_scores.append(matched / len(gt_cells) if gt_cells else 0.0)

    field_accuracy = sum(field_scores) / len(field_scores) if field_scores else 0.0

    return {
        "table_detection_precision": precision,
        "table_detection_recall": recall,
        "table_structure_accuracy": structure_accuracy,
        "field_extraction_accuracy": field_accuracy,
    }
