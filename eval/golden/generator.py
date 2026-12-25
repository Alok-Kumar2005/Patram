#!/usr/bin/env python
"""
Generate and manage golden evaluation sets.

Golden set contains ~60 hand-curated Q&A from public Indian government documents.
Covers: text, table, chart, cross-page, cross-document, unanswerable, Hindi + 1 more Indian language.

Workflow:
1. Draft candidates with LLM into golden_draft.jsonl (verified=false)
2. Use review_tool.py to show page images and accept/fix
3. Only verified items move to golden.jsonl (verified=true)
"""

import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

GOLDEN_DIR = Path(__file__).parent


class QuestionType(str, Enum):
    """Types of questions in the golden set."""

    TEXT = "text"
    TABLE = "table"
    CHART = "chart"
    CROSS_PAGE = "cross_page"
    CROSS_DOCUMENT = "cross_document"
    UNANSWERABLE = "unanswerable"


class Language(str, Enum):
    """Supported languages."""

    ENGLISH = "en"
    HINDI = "hi"
    BENGALI = "bn"  # or another Indian language


@dataclass
class GoldenQA:
    """Single question-answer pair in the golden set."""

    id: str
    question: str
    expected_answer: str
    doc_id: str
    evidence_pages: list[int]  # Page numbers (0-indexed)
    type: QuestionType
    language: Language
    answerable: bool
    verified: bool
    source_url: str = ""
    source_license: str = ""
    reviewer_notes: Optional[str] = None
    created_at: str = ""
    verified_at: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        d = asdict(self)
        d["type"] = self.type.value
        d["language"] = self.language.value
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "GoldenQA":
        """Create from dictionary."""
        data = data.copy()
        data["type"] = QuestionType(data["type"])
        data["language"] = Language(data["language"])
        return cls(**data)


class GoldenSetManager:
    """Manage golden evaluation set."""

    def __init__(self, golden_dir: Path = GOLDEN_DIR):
        self.golden_dir = golden_dir
        self.draft_file = golden_dir / "golden_draft.jsonl"
        self.final_file = golden_dir / "golden.jsonl"

    def add_draft(self, qa: GoldenQA) -> None:
        """Add a draft Q&A to the draft file."""
        qa.verified = False
        qa.created_at = datetime.utcnow().isoformat()

        # Append to JSONL
        with open(self.draft_file, "a") as f:
            f.write(json.dumps(qa.to_dict()) + "\n")

        logger.info(f"Added draft QA: {qa.id}")

    def load_draft(self) -> list[GoldenQA]:
        """Load all draft Q&As."""
        if not self.draft_file.exists():
            return []

        qas = []
        with open(self.draft_file) as f:
            for line in f:
                if line.strip():
                    qa_dict = json.loads(line)
                    qas.append(GoldenQA.from_dict(qa_dict))

        return qas

    def verify_and_finalize(self, draft_id: str, fixes: Optional[dict] = None) -> None:
        """Mark a draft as verified and optionally apply fixes."""
        drafts = self.load_draft()
        draft_qa = None
        remaining_drafts = []

        for qa in drafts:
            if qa.id == draft_id:
                draft_qa = qa
            else:
                remaining_drafts.append(qa)

        if draft_qa is None:
            raise ValueError(f"Draft QA with id {draft_id} not found")

        # Apply fixes if provided
        if fixes:
            for key, value in fixes.items():
                if hasattr(draft_qa, key):
                    setattr(draft_qa, key, value)

        # Mark as verified
        draft_qa.verified = True
        draft_qa.verified_at = datetime.utcnow().isoformat()

        # Append to final file
        with open(self.final_file, "a") as f:
            f.write(json.dumps(draft_qa.to_dict()) + "\n")

        # Remove from draft file
        with open(self.draft_file, "w") as f:
            for qa in remaining_drafts:
                f.write(json.dumps(qa.to_dict()) + "\n")

        logger.info(f"Verified QA: {draft_qa.id}")

    def load_final(self) -> list[GoldenQA]:
        """Load all verified final Q&As."""
        if not self.final_file.exists():
            return []

        qas = []
        with open(self.final_file) as f:
            for line in f:
                if line.strip():
                    qa_dict = json.loads(line)
                    qas.append(GoldenQA.from_dict(qa_dict))

        return qas

    def get_stats(self) -> dict:
        """Get statistics about the golden set."""
        final_qas = self.load_final()
        draft_qas = self.load_draft()

        type_counts = {}
        language_counts = {}
        answerable_counts = {"answerable": 0, "unanswerable": 0}

        for qa in final_qas:
            type_counts[qa.type.value] = type_counts.get(qa.type.value, 0) + 1
            language_counts[qa.language.value] = language_counts.get(qa.language.value, 0) + 1
            if qa.answerable:
                answerable_counts["answerable"] += 1
            else:
                answerable_counts["unanswerable"] += 1

        return {
            "total_verified": len(final_qas),
            "total_draft": len(draft_qas),
            "by_type": type_counts,
            "by_language": language_counts,
            "answerable": answerable_counts,
        }


def print_stats(stats: dict) -> None:
    """Print golden set statistics."""
    print("\n" + "=" * 80)
    print("GOLDEN SET STATISTICS")
    print("=" * 80)
    print(f"Total Verified:  {stats['total_verified']}")
    print(f"Total Draft:     {stats['total_draft']}")
    print(f"\nBy Type:")
    for qtype, count in sorted(stats["by_type"].items()):
        print(f"  {qtype:20s}: {count:3d}")
    print(f"\nBy Language:")
    for lang, count in sorted(stats["by_language"].items()):
        print(f"  {lang:20s}: {count:3d}")
    print(f"\nAnswerability:")
    print(f"  Answerable:      {stats['answerable']['answerable']}")
    print(f"  Unanswerable:    {stats['answerable']['unanswerable']}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    manager = GoldenSetManager()
    stats = manager.get_stats()
    print_stats(stats)
