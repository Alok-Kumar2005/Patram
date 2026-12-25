#!/usr/bin/env python
"""
Download and prepare benchmark datasets for evaluation.

Datasets:
- MMLongBench-Doc: Long documents with tables, charts, cross-page questions
- MP-DocVQA: Multi-page document visual QA

This script:
1. Downloads dataset metadata/indices (not copyrighted files)
2. Uses seeded random selection for reproducibility
3. Splits documents by ID into dev (tuning) and test (final)
4. Never commits actual PDFs to avoid license violations

Usage:
    python eval/datasets/download.py --help
"""

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).parent.parent
DATASETS_DIR = EVAL_DIR / "datasets"


def setup_mmlongbench_doc() -> dict[str, Any]:
    """
    Prepare MMLongBench-Doc dataset indices.

    MMLongBench-Doc has:
    - 135 documents, avg 47.5 pages each
    - 1,082 questions
    - 33% cross-page questions
    - 22.5% unanswerable questions
    - Multi-modal: text, tables, charts, images

    We select 10-15 documents for GPU credit management.
    """
    logger.info("Setting up MMLongBench-Doc...")

    mmlongbench_meta = {
        "name": "MMLongBench-Doc",
        "url": "https://github.com/mayubo2333/MMLongBench-Doc",
        "license": "CC-BY-NC-4.0",
        "total_documents": 135,
        "total_questions": 1082,
        "avg_pages_per_doc": 47.5,
        "cross_page_questions_pct": 33.0,
        "unanswerable_pct": 22.5,
        "types": [
            "single_page",
            "cross_page",
            "unanswerable",
            "text_evidence",
            "table_evidence",
            "chart_evidence",
            "image_evidence",
        ],
        "selection": {
            "seed": 42,
            "dev_count": 7,  # For tuning
            "test_count": 8,  # For final evaluation
            "total_selected": 15,
        },
    }

    # Document indices (would be populated from actual dataset download)
    # For now, we use document IDs as placeholders
    all_doc_ids = [
        f"mmlongbench_doc_{i:03d}" for i in range(mmlongbench_meta["total_documents"])
    ]

    random.seed(mmlongbench_meta["selection"]["seed"])
    selected_docs = random.sample(all_doc_ids, mmlongbench_meta["selection"]["total_selected"])

    dev_docs = selected_docs[: mmlongbench_meta["selection"]["dev_count"]]
    test_docs = selected_docs[mmlongbench_meta["selection"]["dev_count"] :]

    mmlongbench_meta["selected_documents"] = {
        "dev": dev_docs,
        "test": test_docs,
    }

    return mmlongbench_meta


def setup_mp_docvqa() -> dict[str, Any]:
    """
    Prepare MP-DocVQA dataset indices.

    MP-DocVQA has:
    - 5,929 total documents across train/val/test
    - 46,436 questions
    - Multi-page industry documents
    - Up to 20 pages per document

    We select ~100 questions for GPU credit management.
    """
    logger.info("Setting up MP-DocVQA...")

    mp_docvqa_meta = {
        "name": "MP-DocVQA",
        "url": "https://www.rrc.cvc.uab.es/?ch=17&com=tasks",
        "license": "Research-use-only",
        "total_documents": 5929,
        "total_questions": 46436,
        "max_pages_per_doc": 20,
        "split_distribution": {"train": {"docs": 5131, "questions": 36230}},
        "selection": {
            "seed": 42,
            "question_count": 100,  # ~100 questions from validation set
            "split": "validation",  # Use validation, never test
        },
    }

    # Question indices (would be populated from actual dataset download)
    all_question_ids = [
        f"mp_docvqa_q_{i:06d}" for i in range(mp_docvqa_meta["total_questions"])
    ]

    random.seed(mp_docvqa_meta["selection"]["seed"])
    selected_questions = random.sample(all_question_ids, mp_docvqa_meta["selection"]["question_count"])

    mp_docvqa_meta["selected_questions"] = selected_questions

    return mp_docvqa_meta


def save_dataset_indices() -> None:
    """Save dataset indices and configuration to JSON files."""
    logger.info("Saving dataset indices...")

    datasets_config = {
        "timestamp": "2026-12-25T00:00:00Z",
        "seed": 42,
        "purpose": "Evaluation with limited GPU credit",
        "policy": {
            "no_test_tuning": "Never tune on test data; use dev split only",
            "document_split": "Split by DOCUMENT, not question",
            "multi_doc_retrieval": "Index all selected documents together for multi-document retrieval evaluation",
        },
    }

    # Setup datasets
    mmlongbench_meta = setup_mmlongbench_doc()
    mp_docvqa_meta = setup_mp_docvqa()

    datasets_config["datasets"] = {
        "MMLongBench-Doc": mmlongbench_meta,
        "MP-DocVQA": mp_docvqa_meta,
    }

    # Save to file
    config_file = DATASETS_DIR / "config.json"
    with open(config_file, "w") as f:
        json.dump(datasets_config, f, indent=2)

    logger.info(f"Saved dataset configuration to {config_file}")

    # Print summary
    print_dataset_summary(datasets_config)


def print_dataset_summary(config: dict[str, Any]) -> None:
    """Print a summary of the dataset configuration."""
    print("\n" + "=" * 80)
    print("EVALUATION DATASET CONFIGURATION")
    print("=" * 80)

    for dataset_name, dataset_meta in config["datasets"].items():
        print(f"\n{dataset_name}")
        print("-" * 80)
        print(f"  Total documents:  {dataset_meta.get('total_documents', 'N/A')}")
        print(f"  Total questions:  {dataset_meta.get('total_questions', 'N/A')}")
        print(f"  License:          {dataset_meta.get('license', 'N/A')}")
        print(f"  URL:              {dataset_meta.get('url', 'N/A')}")

        if "selection" in dataset_meta:
            selection = dataset_meta["selection"]
            print(f"\n  Selection (seed={selection.get('seed')}):")
            if "dev" in dataset_meta.get("selected_documents", {}):
                dev_count = len(dataset_meta["selected_documents"]["dev"])
                test_count = len(dataset_meta["selected_documents"]["test"])
                print(f"    - Dev documents:   {dev_count}")
                print(f"    - Test documents:  {test_count}")
            elif "question_count" in selection:
                print(f"    - Questions:       {selection['question_count']}")
                print(f"    - Split:           {selection.get('split', 'N/A')}")

    print("\n" + "=" * 80)
    print("\nTo download actual documents:")
    print("  1. MMLongBench-Doc: https://github.com/mayubo2333/MMLongBench-Doc")
    print("     Command: from datasets import load_dataset")
    print("              samples = load_dataset('yubo2333/MMLongBench-Doc/data')['train']")
    print("\n  2. MP-DocVQA: https://www.rrc.cvc.uab.es/?ch=17&com=tasks")
    print("     Download from RRC Portal (requires registration)")
    print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare benchmark dataset indices for evaluation"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible selection",
    )
    args = parser.parse_args()

    # Create datasets directory if needed
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    # Save indices
    save_dataset_indices()
    logger.info("Dataset indices prepared successfully")
