#!/usr/bin/env python
"""
One-command to prepare and validate all evaluation datasets.

Usage:
    python eval/prepare.py --all
    python eval/prepare.py --datasets
    python eval/prepare.py --golden
    python eval/prepare.py --stats

Done when: one command fetches everything and prints counts per type and split.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from datasets.download import setup_mmlongbench_doc, setup_mp_docvqa
from golden.generator import GoldenSetManager, print_stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).parent


def prepare_datasets() -> None:
    """Prepare dataset indices."""
    logger.info("Preparing dataset indices...")

    datasets_dir = EVAL_DIR / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)

    config = {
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

    config["datasets"] = {
        "MMLongBench-Doc": mmlongbench_meta,
        "MP-DocVQA": mp_docvqa_meta,
    }

    # Save to file
    config_file = datasets_dir / "config.json"
    with open(config_file, "w") as f:
        json.dump(config, f, indent=2)

    logger.info(f"Saved dataset configuration to {config_file}")

    return config


def print_dataset_summary(config: dict[str, Any]) -> None:
    """Print a summary of the dataset configuration."""
    print("\n" + "=" * 100)
    print("EVALUATION DATASETS")
    print("=" * 100)

    for dataset_name, dataset_meta in config["datasets"].items():
        print(f"\n{dataset_name}")
        print("-" * 100)
        print(f"  Total documents:  {dataset_meta.get('total_documents', 'N/A')}")
        print(f"  Total questions:  {dataset_meta.get('total_questions', 'N/A')}")
        print(f"  License:          {dataset_meta.get('license', 'N/A')}")
        print(f"  URL:              {dataset_meta.get('url', 'N/A')}")

        if "selection" in dataset_meta:
            selection = dataset_meta["selection"]
            print(f"\n  Selection (seed={selection.get('seed')}):")
            if "dev" in dataset_meta.get("selected_documents", {}):
                dev_docs = dataset_meta["selected_documents"]["dev"]
                test_docs = dataset_meta["selected_documents"]["test"]
                print(f"    - Dev documents:   {len(dev_docs)}")
                print(f"      {dev_docs[:2]}{'...' if len(dev_docs) > 2 else ''}")
                print(f"    - Test documents:  {len(test_docs)}")
                print(f"      {test_docs[:2]}{'...' if len(test_docs) > 2 else ''}")
            elif "question_count" in selection:
                print(f"    - Questions:       {selection['question_count']}")
                print(f"    - Split:           {selection.get('split', 'N/A')}")


def prepare_golden() -> None:
    """Initialize golden set structure."""
    logger.info("Preparing golden set structure...")

    golden_dir = EVAL_DIR / "golden"
    golden_dir.mkdir(parents=True, exist_ok=True)

    # Create empty placeholder files
    draft_file = golden_dir / "golden_draft.jsonl"
    final_file = golden_dir / "golden.jsonl"

    for f in [draft_file, final_file]:
        if not f.exists():
            f.touch()
            logger.info(f"Created {f}")


def print_golden_summary() -> None:
    """Print golden set summary."""
    manager = GoldenSetManager(EVAL_DIR / "golden")
    stats = manager.get_stats()

    print("\n" + "=" * 100)
    print("GOLDEN EVALUATION SET")
    print("=" * 100)
    print_stats(stats)


def print_full_summary(config: dict[str, Any]) -> None:
    """Print complete evaluation summary."""
    print("\n" + "=" * 100)
    print("EVALUATION PREPARATION COMPLETE")
    print("=" * 100)

    print_dataset_summary(config)
    print_golden_summary()

    print("\n" + "=" * 100)
    print("NEXT STEPS")
    print("=" * 100)
    print("""
1. Download benchmark datasets:
   - MMLongBench-Doc: https://github.com/mayubo2333/MMLongBench-Doc
     from datasets import load_dataset
     samples = load_dataset('yubo2333/MMLongBench-Doc/data')['train']
   
   - MP-DocVQA: https://www.rrc.cvc.uab.es/?ch=17&com=tasks
     Register and download from RRC Portal

2. Create golden evaluation set:
   - Draft candidates with LLM reader
   - Review with: python eval/golden/review_tool.py --draft
   - Only verified items move to golden.jsonl

3. Build multi-document retrieval test:
   - Index all selected documents together
   - Test cross-document retrieval capability

4. Run evaluation:
   - python eval/run.py --config eval/datasets/config.json
""")
    print("=" * 100 + "\n")


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Prepare all evaluation datasets in one command"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Prepare datasets, golden set, and print full summary",
    )
    parser.add_argument(
        "--datasets",
        action="store_true",
        help="Prepare dataset indices only",
    )
    parser.add_argument(
        "--golden",
        action="store_true",
        help="Initialize golden set structure",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print evaluation statistics",
    )

    args = parser.parse_args()

    if not (args.all or args.datasets or args.golden or args.stats):
        parser.print_help()
        sys.exit(1)

    try:
        if args.all or args.datasets:
            config = prepare_datasets()

        if args.all or args.golden:
            prepare_golden()

        if args.all:
            print_full_summary(config)
        elif args.datasets:
            print_dataset_summary(config)
        elif args.stats:
            print_full_summary(prepare_datasets())

    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
