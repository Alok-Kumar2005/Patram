#!/usr/bin/env python
"""
Review tool for golden set annotation.

Shows page images beside each draft Q&A item so a human can:
- Accept the item as-is (verified=true)
- Fix the question/answer
- Fix the page range
- Mark as unanswerable
- Reject and delete

Workflow:
1. python review_tool.py --draft
   Shows each draft Q&A with its evidence pages
2. User decides: accept / fix / reject
3. Verified items move to golden.jsonl
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

from generator import GoldenQA, GoldenSetManager, Language, QuestionType

logger = logging.getLogger(__name__)

GOLDEN_DIR = Path(__file__).parent


class ReviewSession:
    """Interactive review session for golden set items."""

    def __init__(self, manager: GoldenSetManager):
        self.manager = manager
        self.current_idx = 0

    def show_menu(self) -> None:
        """Display review menu."""
        print("\n" + "-" * 80)
        print("GOLDEN SET REVIEW OPTIONS")
        print("-" * 80)
        print("  [a] Accept as-is")
        print("  [f] Fix question/answer/pages")
        print("  [u] Mark as unanswerable")
        print("  [r] Reject and skip")
        print("  [n] Next")
        print("  [p] Previous")
        print("  [q] Quit")
        print("-" * 80)

    def show_qa(self, qa: GoldenQA) -> None:
        """Display a Q&A item for review."""
        print("\n" + "=" * 80)
        print(f"ITEM {self.current_idx + 1} | ID: {qa.id}")
        print("=" * 80)
        print(f"Document:        {qa.doc_id}")
        print(f"Evidence Pages:  {qa.evidence_pages}")
        print(f"Type:            {qa.type.value}")
        print(f"Language:        {qa.language.value}")
        print(f"Answerable:      {qa.answerable}")
        print(f"Source:          {qa.source_url}")
        print(f"License:         {qa.source_license}")
        print("-" * 80)
        print(f"\nQUESTION:\n{qa.question}\n")
        print(f"EXPECTED ANSWER:\n{qa.expected_answer}\n")

        if qa.reviewer_notes:
            print(f"REVIEWER NOTES:\n{qa.reviewer_notes}\n")

        print("=" * 80)
        print("[In a GUI version, page images would be shown here]")
        print("=" * 80)

    def get_input(self, prompt: str) -> str:
        """Get user input."""
        return input(prompt).strip().lower()

    def handle_fix(self, qa: GoldenQA) -> Optional[dict]:
        """Get fixes from user."""
        fixes = {}

        print("\nEnter fields to fix (leave blank to skip):")

        answer = input("  New answer (or ENTER to skip): ").strip()
        if answer:
            fixes["expected_answer"] = answer

        pages_str = input("  Evidence pages comma-separated (or ENTER to skip): ").strip()
        if pages_str:
            try:
                fixes["evidence_pages"] = [int(p.strip()) for p in pages_str.split(",")]
            except ValueError:
                print("  Invalid page numbers, skipping")

        question = input("  New question (or ENTER to skip): ").strip()
        if question:
            fixes["question"] = question

        notes = input("  Reviewer notes (or ENTER to skip): ").strip()
        if notes:
            fixes["reviewer_notes"] = notes

        return fixes if fixes else None

    def review_drafts(self) -> None:
        """Interactive review loop."""
        drafts = self.manager.load_draft()

        if not drafts:
            print("No draft items to review")
            return

        print(f"\nLoaded {len(drafts)} draft items for review\n")

        while self.current_idx < len(drafts):
            qa = drafts[self.current_idx]
            self.show_qa(qa)
            self.show_menu()

            choice = self.get_input("Choice: ")

            if choice == "a":
                self.manager.verify_and_finalize(qa.id)
                print(f"✓ Verified: {qa.id}")
                drafts.pop(self.current_idx)

            elif choice == "f":
                fixes = self.handle_fix(qa)
                if fixes:
                    self.manager.verify_and_finalize(qa.id, fixes)
                    print(f"✓ Verified with fixes: {qa.id}")
                    drafts.pop(self.current_idx)
                else:
                    print("No changes made")

            elif choice == "u":
                qa.answerable = False
                self.manager.verify_and_finalize(qa.id)
                print(f"✓ Marked unanswerable: {qa.id}")
                drafts.pop(self.current_idx)

            elif choice == "r":
                # Just skip, don't verify
                print(f"✗ Rejected: {qa.id}")
                self.current_idx += 1

            elif choice == "n":
                if self.current_idx < len(drafts) - 1:
                    self.current_idx += 1
                else:
                    print("At last item")

            elif choice == "p":
                if self.current_idx > 0:
                    self.current_idx -= 1
                else:
                    print("At first item")

            elif choice == "q":
                print("Exiting review")
                break

            else:
                print("Invalid choice")


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Review tool for golden set annotation"
    )
    parser.add_argument(
        "--draft",
        action="store_true",
        help="Review draft items",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show statistics",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    manager = GoldenSetManager()

    if args.stats:
        from generator import print_stats

        stats = manager.get_stats()
        print_stats(stats)

    elif args.draft:
        session = ReviewSession(manager)
        session.review_drafts()
        stats = manager.get_stats()
        print_stats(stats)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
