"""Unified chunking interface and strategies for parsed document pages."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

ChunkStrategyName = Literal["whole_page", "fixed_size", "structure_aware"]
ElementType = Literal[
    "page",
    "heading",
    "paragraph",
    "table",
    "chart",
    "list",
    "cropped_table",
    "cropped_chart",
]

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$")
_CHART_MARKER_RE = re.compile(
    r"^\s*(?:\*{0,2})(?:chart|figure|graph|diagram|plot)\b",
    re.IGNORECASE,
)
_HTML_TABLE_RE = re.compile(r"<table\b", re.IGNORECASE)
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


class Chunk(BaseModel):
    """Chunk payload stored in the vector store with full citation metadata."""

    model_config = ConfigDict(frozen=True)

    collection: str
    doc_id: str
    filename: str
    page_number: int  # 1-based
    chunk_id: str
    element_type: ElementType
    format: str
    strategy: ChunkStrategyName
    text: str


@dataclass(frozen=True)
class ChunkContext:
    """Metadata attached to every chunk generated from a parsed page."""

    collection: str
    doc_id: str
    filename: str
    page_number: int  # 1-based
    format: str


def detect_visual_elements(text: str) -> tuple[bool, bool]:
    """Heuristically detect whether a parsed page contains tables or charts."""
    if not text.strip():
        return False, False
    lines = text.splitlines()
    has_table = bool(_HTML_TABLE_RE.search(text)) or any(
        _TABLE_SEP_RE.match(line) for line in lines
    )
    has_chart = any(_CHART_MARKER_RE.match(line) for line in lines)
    return has_table, has_chart


def _make_chunk(
    ctx: ChunkContext,
    *,
    index: int,
    element_type: ElementType,
    strategy: ChunkStrategyName,
    text: str,
) -> Chunk:
    return Chunk(
        collection=ctx.collection,
        doc_id=ctx.doc_id,
        filename=ctx.filename,
        page_number=ctx.page_number,
        chunk_id=f"{ctx.doc_id}:p{ctx.page_number}:{strategy}:{index}",
        element_type=element_type,
        format=ctx.format,
        strategy=strategy,
        text=text.strip(),
    )


class BaseChunker(ABC):
    """Common interface for all chunking strategies."""

    strategy: ChunkStrategyName

    @abstractmethod
    def chunk(self, text: str, context: ChunkContext) -> list[Chunk]:
        """Split parsed page text into indexed chunks."""


class WholePageChunker(BaseChunker):
    """(a) Keep each parsed page as a single chunk."""

    strategy: ChunkStrategyName = "whole_page"

    def chunk(self, text: str, context: ChunkContext) -> list[Chunk]:
        cleaned = text.strip()
        if not cleaned:
            return []
        return [
            _make_chunk(
                context,
                index=0,
                element_type="page",
                strategy=self.strategy,
                text=cleaned,
            )
        ]


def _split_fixed_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping windows, preferring clean whitespace boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    parts: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            # Prefer breaking on newline or space inside the last 20% of the window.
            floor = start + int(chunk_size * 0.8)
            split_at = max(
                cleaned.rfind("\n", floor, end),
                cleaned.rfind(" ", floor, end),
            )
            if split_at > start:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            parts.append(piece)

        if end >= length:
            break
        next_start = max(start + 1, end - chunk_overlap)
        start = next_start

    return parts


class FixedSizeChunker(BaseChunker):
    """(b) Fixed-size character chunking with overlap."""

    strategy: ChunkStrategyName = "fixed_size"

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, text: str, context: ChunkContext) -> list[Chunk]:
        pieces = _split_fixed_text(text, self.chunk_size, self.chunk_overlap)
        return [
            _make_chunk(
                context,
                index=idx,
                element_type="paragraph",
                strategy=self.strategy,
                text=piece,
            )
            for idx, piece in enumerate(pieces)
        ]


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") or (stripped.count("|") >= 2)


def _split_markdown_table(table_lines: list[str], max_chars: int) -> list[str]:
    """Keep a markdown table intact when possible; otherwise repeat headers on every split."""
    full_table = "\n".join(table_lines).strip()
    if len(full_table) <= max_chars:
        return [full_table]

    # Identify header + separator lines (first 2 lines if line 1 is separator).
    if len(table_lines) >= 2 and _TABLE_SEP_RE.match(table_lines[1]):
        header_lines = table_lines[:2]
        body_lines = table_lines[2:]
    else:
        header_lines = table_lines[:1]
        body_lines = table_lines[1:]

    if not body_lines:
        return [full_table]

    header_block = "\n".join(header_lines)
    chunks: list[str] = []
    current_rows: list[str] = []
    current_len = len(header_block)

    for row in body_lines:
        row_len = len(row) + 1
        if current_rows and current_len + row_len > max_chars:
            chunks.append("\n".join([*header_lines, *current_rows]).strip())
            current_rows = [row]
            current_len = len(header_block) + row_len
        else:
            current_rows.append(row)
            current_len += row_len

    if current_rows:
        chunks.append("\n".join([*header_lines, *current_rows]).strip())

    return chunks


class StructureAwareChunker(BaseChunker):
    """(c) Split by headings, keep each table/chart intact, repeat headers when splitting tables."""

    strategy: ChunkStrategyName = "structure_aware"

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, text: str, context: ChunkContext) -> list[Chunk]:
        if not text.strip():
            return []

        lines = text.splitlines()
        results: list[Chunk] = []
        heading_stack: list[tuple[int, str]] = []
        prose_buffer: list[str] = []
        idx = 0

        def _heading_prefix() -> str:
            if not heading_stack:
                return ""
            return " > ".join(title for _, title in heading_stack) + "\n"

        def _emit(element_type: ElementType, body: str, *, include_heading: bool = True) -> None:
            cleaned = body.strip()
            if not cleaned:
                return
            prefix = _heading_prefix() if include_heading else ""
            # Avoid duplicating the heading if body already starts with it.
            if prefix and cleaned.startswith(prefix.strip()):
                full_text = cleaned
            else:
                full_text = f"{prefix}{cleaned}" if prefix else cleaned
            results.append(
                _make_chunk(
                    context,
                    index=len(results),
                    element_type=element_type,
                    strategy=self.strategy,
                    text=full_text,
                )
            )

        def _flush_prose() -> None:
            nonlocal prose_buffer
            if not prose_buffer:
                return
            raw = "\n".join(prose_buffer).strip()
            prose_buffer = []
            if not raw:
                return
            is_list = all(
                _LIST_ITEM_RE.match(ln) or not ln.strip() for ln in raw.splitlines()
            )
            element_type: ElementType = "list" if is_list else "paragraph"
            prefix_len = len(_heading_prefix())
            max_body = max(100, self.chunk_size - prefix_len)
            for piece in _split_fixed_text(raw, max_body, min(self.chunk_overlap, max_body - 1)):
                _emit(element_type, piece)

        while idx < len(lines):
            line = lines[idx]
            stripped = line.strip()

            # 1. Markdown heading
            heading_match = _HEADING_RE.match(stripped)
            if heading_match:
                _flush_prose()
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                idx += 1
                continue

            # 2. Markdown pipe table
            if _is_table_line(line) and (
                idx + 1 < len(lines)
                and (_TABLE_SEP_RE.match(lines[idx + 1]) or _is_table_line(lines[idx + 1]))
            ):
                _flush_prose()
                table_lines: list[str] = []
                while idx < len(lines) and _is_table_line(lines[idx]):
                    table_lines.append(lines[idx])
                    idx += 1
                for table_chunk in _split_markdown_table(table_lines, self.chunk_size):
                    _emit("table", table_chunk)
                continue

            # 3. Chart / figure description block (keep contiguous lines together as one chunk)
            if _CHART_MARKER_RE.match(line):
                _flush_prose()
                chart_lines: list[str] = [line]
                idx += 1
                while idx < len(lines):
                    nxt = lines[idx]
                    if (
                        not nxt.strip()
                        or _HEADING_RE.match(nxt.strip())
                        or _is_table_line(nxt)
                    ):
                        break
                    chart_lines.append(nxt)
                    idx += 1
                _emit("chart", "\n".join(chart_lines))
                continue

            # 4. Blank line ends current prose block
            if not stripped:
                _flush_prose()
                idx += 1
                continue

            prose_buffer.append(line)
            idx += 1

        _flush_prose()

        # If a page contained only headings with no body text, emit the heading path itself.
        if not results and heading_stack:
            _emit("heading", heading_stack[-1][1], include_heading=False)

        return results


def get_chunker(
    strategy: ChunkStrategyName,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> BaseChunker:
    """Instantiate the requested chunking strategy."""
    if strategy == "whole_page":
        return WholePageChunker()
    if strategy == "fixed_size":
        return FixedSizeChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if strategy == "structure_aware":
        return StructureAwareChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    raise ValueError(f"Unsupported chunk strategy: {strategy!r}")

