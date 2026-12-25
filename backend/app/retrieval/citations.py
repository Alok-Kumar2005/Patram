"""LLM answer JSON parsing and strict code-level citation validation."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from backend.app.retrieval.schemas import NOT_FOUND_TEXT, Citation, RetrievedChunk

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_MAX_SNIPPET_CHARS = 240


@dataclass(frozen=True)
class ParsedLLMAnswer:
    """Structured answer parsed from raw LLM output."""

    answer: str
    not_found: bool
    raw_citations: list[dict[str, Any]]


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    stripped = raw_text.strip()
    if not stripped:
        return None

    candidates = [stripped]
    fence_match = _FENCE_RE.search(stripped)
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def parse_llm_answer_json(raw_text: str) -> ParsedLLMAnswer:
    """Parse strict JSON answer from LLM output; treat plain NOT_FOUND as abstention."""
    data = _extract_json_object(raw_text)
    if data is None:
        cleaned = raw_text.strip()
        if not cleaned or cleaned.upper() == NOT_FOUND_TEXT:
            return ParsedLLMAnswer(answer=NOT_FOUND_TEXT, not_found=True, raw_citations=[])
        return ParsedLLMAnswer(answer=cleaned, not_found=False, raw_citations=[])

    answer_text = str(data.get("answer", "")).strip()
    not_found = bool(data.get("not_found", False))
    if not answer_text or answer_text.upper() == NOT_FOUND_TEXT:
        not_found = True
        answer_text = NOT_FOUND_TEXT

    raw_cits = data.get("citations")
    citations = [c for c in raw_cits if isinstance(c, dict)] if isinstance(raw_cits, list) else []
    return ParsedLLMAnswer(
        answer=answer_text,
        not_found=not_found,
        raw_citations=citations,
    )


def validate_citations(
    raw_citations: Sequence[dict[str, Any]],
    retrieved_chunks: Sequence[RetrievedChunk],
) -> list[Citation]:
    """Keep ONLY citations whose ``(doc_id, page)`` is among the retrieved pages.

    If ``doc_id`` is omitted by the model, allow resolution only when ``(filename, page)``
    uniquely identifies a single retrieved page.
    """
    by_doc_page: dict[tuple[str, int], list[RetrievedChunk]] = {}
    by_file_page: dict[tuple[str, int], set[str]] = {}

    for chunk in retrieved_chunks:
        key = (chunk.doc_id, chunk.page_number)
        by_doc_page.setdefault(key, []).append(chunk)
        if chunk.filename:
            by_file_page.setdefault((chunk.filename, chunk.page_number), set()).add(chunk.doc_id)

    validated: list[Citation] = []
    seen: set[tuple[str, int, str]] = set()

    for raw in raw_citations:
        raw_page = raw.get("page", raw.get("page_number"))
        try:
            page = int(raw_page)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue

        doc_id = str(raw.get("doc_id", "")).strip()
        filename = str(raw.get("filename", "")).strip()

        if doc_id:
            if (doc_id, page) not in by_doc_page:
                continue
        elif filename:
            candidates = by_file_page.get((filename, page), set())
            if len(candidates) != 1:
                continue
            doc_id = next(iter(candidates))
        else:
            continue

        page_chunks = by_doc_page[(doc_id, page)]
        canonical_filename = page_chunks[0].filename or filename
        snippet = str(raw.get("snippet", "")).strip()
        if not snippet:
            snippet = page_chunks[0].text.strip()[:_MAX_SNIPPET_CHARS]
        elif len(snippet) > _MAX_SNIPPET_CHARS:
            snippet = snippet[:_MAX_SNIPPET_CHARS].rstrip() + "..."

        dedup_key = (doc_id, page, snippet)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        validated.append(
            Citation(
                doc_id=doc_id,
                filename=canonical_filename,
                page=page,
                snippet=snippet,
            )
        )

    return validated

