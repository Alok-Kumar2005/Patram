#!/usr/bin/env python
"""
Experiment configurations for systematic evaluation.

Each experiment varies ONE variable at a time while keeping others constant.

Experiments:
1. parse_format: markdown vs html vs json
2. chunk_strategy: whole_page vs fixed_size vs structure_aware
3. cropped_parsing: whole page vs extra table/chart crops
4. retrieval_mode: dense vs sparse vs hybrid
5. rerank: on vs off
6. query_translation: on vs off
7. visual_check: on vs off
8. answer_check: corrective loop on vs off
"""

from dataclasses import dataclass
from typing import Any

# ============================================================================
# Experiment Definitions
# ============================================================================


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment."""

    name: str
    description: str
    variable: str
    values: list[Any]
    baseline_config: dict[str, Any]


# Parse format experiment
PARSE_FORMAT_EXPERIMENT = ExperimentConfig(
    name="parse_format",
    description="Compare markdown vs html vs json parsing output format",
    variable="parse_format",
    values=["markdown", "html", "json"],
    baseline_config={
        "chunk_strategy": "structure_aware",
        "retrieval_mode": "hybrid",
        "rerank_enabled": True,
        "translate_query": True,
        "visual_check": False,
        "answer_check": False,
        "cropped_parsing": False,
    },
)

# Chunk strategy experiment
CHUNK_STRATEGY_EXPERIMENT = ExperimentConfig(
    name="chunk_strategy",
    description="Compare whole_page vs fixed_size vs structure_aware chunking",
    variable="chunk_strategy",
    values=["whole_page", "fixed_size", "structure_aware"],
    baseline_config={
        "parse_format": "markdown",
        "retrieval_mode": "hybrid",
        "rerank_enabled": True,
        "translate_query": True,
        "visual_check": False,
        "answer_check": False,
        "cropped_parsing": False,
    },
)

# Cropped parsing experiment
CROPPED_PARSING_EXPERIMENT = ExperimentConfig(
    name="cropped_parsing",
    description="Compare whole page vs extra table/chart crops for parsing",
    variable="cropped_parsing",
    values=[False, True],
    baseline_config={
        "parse_format": "markdown",
        "chunk_strategy": "structure_aware",
        "retrieval_mode": "hybrid",
        "rerank_enabled": True,
        "translate_query": True,
        "visual_check": False,
        "answer_check": False,
    },
)

# Retrieval mode experiment
RETRIEVAL_MODE_EXPERIMENT = ExperimentConfig(
    name="retrieval_mode",
    description="Compare dense vs sparse vs hybrid retrieval",
    variable="retrieval_mode",
    values=["dense", "sparse", "hybrid"],
    baseline_config={
        "parse_format": "markdown",
        "chunk_strategy": "structure_aware",
        "rerank_enabled": True,
        "translate_query": True,
        "visual_check": False,
        "answer_check": False,
        "cropped_parsing": False,
    },
)

# Reranking experiment
RERANK_EXPERIMENT = ExperimentConfig(
    name="rerank",
    description="Compare retrieval with and without reranking",
    variable="rerank_enabled",
    values=[False, True],
    baseline_config={
        "parse_format": "markdown",
        "chunk_strategy": "structure_aware",
        "retrieval_mode": "hybrid",
        "translate_query": True,
        "visual_check": False,
        "answer_check": False,
        "cropped_parsing": False,
    },
)

# Query translation experiment
QUERY_TRANSLATION_EXPERIMENT = ExperimentConfig(
    name="query_translation",
    description="Compare with and without query translation for Indian languages",
    variable="translate_query",
    values=[False, True],
    baseline_config={
        "parse_format": "markdown",
        "chunk_strategy": "structure_aware",
        "retrieval_mode": "hybrid",
        "rerank_enabled": True,
        "visual_check": False,
        "answer_check": False,
        "cropped_parsing": False,
    },
)

# Visual check experiment
VISUAL_CHECK_EXPERIMENT = ExperimentConfig(
    name="visual_check",
    description="Compare with and without visual check on weak retrieval scores",
    variable="visual_check",
    values=[False, True],
    baseline_config={
        "parse_format": "markdown",
        "chunk_strategy": "structure_aware",
        "retrieval_mode": "hybrid",
        "rerank_enabled": True,
        "translate_query": True,
        "answer_check": False,
        "cropped_parsing": False,
    },
)

# Answer check experiment (corrective loop)
ANSWER_CHECK_EXPERIMENT = ExperimentConfig(
    name="answer_check",
    description="Compare with and without answer verification and retry loop",
    variable="answer_check",
    values=[False, True],
    baseline_config={
        "parse_format": "markdown",
        "chunk_strategy": "structure_aware",
        "retrieval_mode": "hybrid",
        "rerank_enabled": True,
        "translate_query": True,
        "visual_check": False,
        "cropped_parsing": False,
    },
)


# Experiment registry
EXPERIMENTS = {
    "parse_format": PARSE_FORMAT_EXPERIMENT,
    "chunk_strategy": CHUNK_STRATEGY_EXPERIMENT,
    "cropped_parsing": CROPPED_PARSING_EXPERIMENT,
    "retrieval_mode": RETRIEVAL_MODE_EXPERIMENT,
    "rerank": RERANK_EXPERIMENT,
    "query_translation": QUERY_TRANSLATION_EXPERIMENT,
    "visual_check": VISUAL_CHECK_EXPERIMENT,
    "answer_check": ANSWER_CHECK_EXPERIMENT,
}


# ============================================================================
# Experiment Runner Utilities
# ============================================================================


def get_experiment_configs(experiment_name: str) -> list[dict[str, Any]]:
    """
    Get list of configurations for an experiment.

    Each config varies only the experiment variable.
    """
    if experiment_name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment_name}")

    experiment = EXPERIMENTS[experiment_name]
    configs = []

    for value in experiment.values:
        config = experiment.baseline_config.copy()
        config[experiment.variable] = value
        config["experiment_name"] = experiment_name
        config["experiment_value"] = value
        configs.append(config)

    return configs


def print_experiment_summary(experiment_name: str) -> None:
    """Print summary of experiment configuration."""
    if experiment_name not in EXPERIMENTS:
        print(f"Unknown experiment: {experiment_name}")
        return

    experiment = EXPERIMENTS[experiment_name]

    print("\n" + "=" * 100)
    print(f"EXPERIMENT: {experiment.name}")
    print("=" * 100)
    print(f"\nDescription: {experiment.description}")
    print(f"\nVariable: {experiment.variable}")
    print(f"Values: {experiment.values}")
    print(f"\nBaseline Configuration:")
    for key, value in experiment.baseline_config.items():
        print(f"  {key:<25s}: {value}")
    print("=" * 100 + "\n")


def compare_experiment_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compare results from an experiment.

    Args:
        results: List of result dictionaries, one per experiment value

    Returns:
        Comparison dictionary with best config and deltas
    """
    if not results:
        return {}

    # Extract key metrics
    metrics = [
        "avg_exact_match",
        "avg_anls",
        "avg_doc_recall_at_3",
        "avg_page_recall_at_3",
        "avg_citation_f1",
        "false_answer_rate",
        "avg_latency_per_query",
    ]

    comparison = {
        "experiment": results[0].get("config", {}).get("experiment_name", "unknown"),
        "variable": results[0].get("config", {}).get("variable", "unknown"),
        "results": [],
        "best_config": {},
    }

    # Collect metrics for each config
    for result in results:
        config_name = str(result.get("config", {}).get("experiment_value", "unknown"))
        config_metrics = {
            "config": config_name,
            "metrics": {metric: result.get(metric, 0.0) for metric in metrics},
        }
        comparison["results"].append(config_metrics)

    # Determine best config (highest avg_exact_match)
    best_em = max(r["metrics"]["avg_exact_match"] for r in comparison["results"])
    best_config = next(
        r for r in comparison["results"] if r["metrics"]["avg_exact_match"] == best_em
    )
    comparison["best_config"] = best_config["config"]

    return comparison


def print_experiment_comparison(comparison: dict[str, Any]) -> None:
    """Print experiment comparison table."""
    print("\n" + "=" * 120)
    print(f"EXPERIMENT COMPARISON: {comparison['experiment']}")
    print("=" * 120)

    # Header
    configs = [r["config"] for r in comparison["results"]]
    header = f"{'Metric':<30}"
    for config in configs:
        header += f" {str(config):>15}"
    print(f"\n{header}")
    print("-" * 120)

    # Metrics
    metrics_to_show = [
        ("Exact Match", "avg_exact_match"),
        ("ANLS", "avg_anls"),
        ("Doc Recall@3", "avg_doc_recall_at_3"),
        ("Page Recall@3", "avg_page_recall_at_3"),
        ("Citation F1", "avg_citation_f1"),
        ("False Answer Rate", "false_answer_rate"),
        ("Latency (s)", "avg_latency_per_query"),
    ]

    for metric_label, metric_key in metrics_to_show:
        row = f"{metric_label:<30}"
        for result in comparison["results"]:
            value = result["metrics"].get(metric_key, 0.0)
            if "latency" in metric_key:
                row += f" {value:>15.2f}"
            else:
                row += f" {value:>15.4f}"
        print(row)

    print("\n" + "-" * 120)
    print(f"Best Configuration: {comparison['best_config']}")
    print("=" * 120 + "\n")


def generate_experiment_report(
    experiment_name: str, results: list[dict[str, Any]]
) -> str:
    """
    Generate markdown report for an experiment.

    Args:
        experiment_name: Name of the experiment
        results: List of result dictionaries

    Returns:
        Markdown formatted report
    """
    comparison = compare_experiment_results(results)
    experiment = EXPERIMENTS.get(experiment_name)

    report = f"# Experiment Report: {experiment_name}\n\n"
    report += f"**Description:** {experiment.description}\n\n"
    report += f"**Variable:** {experiment.variable}\n\n"
    report += f"**Values Tested:** {', '.join(str(v) for v in experiment.values)}\n\n"

    report += "## Results\n\n"
    report += "| Config | EM | ANLS | Doc R@3 | Page R@3 | Cite F1 | False Ans | Latency |\n"
    report += "|--------|-------|------|---------|----------|---------|-----------|----------|\n"

    for result_summary in comparison["results"]:
        config = result_summary["config"]
        m = result_summary["metrics"]
        report += (
            f"| {config} | {m['avg_exact_match']:.4f} | {m['avg_anls']:.4f} | "
            f"{m['avg_doc_recall_at_3']:.4f} | {m['avg_page_recall_at_3']:.4f} | "
            f"{m['avg_citation_f1']:.4f} | {m['false_answer_rate']:.4f} | "
            f"{m['avg_latency_per_query']:.2f}s |\n"
        )

    report += f"\n**Best Configuration:** {comparison['best_config']}\n\n"

    report += "## Analysis\n\n"
    report += (
        f"The best performing configuration for {experiment.variable} "
        f"was **{comparison['best_config']}**.\n\n"
    )

    # Add specific insights based on experiment type
    if experiment_name == "parse_format":
        report += (
            "This experiment compared different output formats from the document reader. "
            "The format impacts how well structure (headers, lists, tables) is preserved "
            "for downstream chunking and retrieval.\n"
        )
    elif experiment_name == "chunk_strategy":
        report += (
            "This experiment compared chunking strategies. whole_page keeps pages intact, "
            "fixed_size uses overlapping windows, and structure_aware respects document structure.\n"
        )
    elif experiment_name == "retrieval_mode":
        report += (
            "This experiment compared retrieval modes. Dense uses embeddings, sparse uses BM25, "
            "and hybrid combines both with reciprocal rank fusion.\n"
        )

    return report
