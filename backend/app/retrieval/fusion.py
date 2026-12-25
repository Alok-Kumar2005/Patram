"""Pure helper functions for metadata filtering, Reciprocal Rank Fusion, and page grouping."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

from backend.app.core.reader.base import ParseFormat
from backend.app.ingestion.chunking import ChunkStrategyName, detect_visual_elements
from backend.app.retrieval.schemas import PageGroup, RetrievedChunk, ScoreSource

ChunkKey = tuple[str, int, str]


def build_metadata_filter(
    *,
    chunk_strategy: ChunkStrategyName | None = None,
    parse_format: ParseFormat | None = None,
) -> dict[str, Any] | None:
    """Build a Pinecone scalar metadata filter from optional config switches."""
    clauses: list[dict[str, Any]] = []
    if chunk_strategy is not None:
        clauses.append({"strategy": {"$eq": chunk_strategy}})
    if parse_format is not None:
        clauses.append({"format": {"$eq": parse_format}})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _match_to_chunk_fields(match: dict[str, Any]) -> tuple[ChunkKey, dict[str, Any]]:
    meta = dict(match.get("metadata") or {})
    doc_id = str(meta.get("doc_id", ""))
    page_number = int(meta.get("page_number", 0))
    chunk_id = str(meta.get("chunk_id") or match.get("id", ""))
    key: ChunkKey = (doc_id, page_number, chunk_id)
    return key, {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "filename": str(meta.get("filename", "")),
        "page_number": page_number,
        "element_type": str(meta.get("element_type", "paragraph")),
        "text": str(meta.get("text", "")),
        "format": str(meta.get("format", "markdown")),
        "strategy": str(meta.get("strategy", "structure_aware")),
    }


def normalize_single_mode_hits(
    matches: Sequence[dict[str, Any]],
    *,
    source: ScoreSource,
    top_k: int,
) -> list[RetrievedChunk]:
    """Convert raw dense or sparse hits into deduplicated RetrievedChunk objects."""
    seen: set[ChunkKey] = set()
    results: list[RetrievedChunk] = []
    for match in matches:
        key, fields = _match_to_chunk_fields(match)
        if key in seen:
            continue
        seen.add(key)
        raw_score = float(match.get("score", 0.0))
        results.append(
            RetrievedChunk(
                **fields,
                dense_score=raw_score if source == "dense" else None,
                sparse_score=raw_score if source == "sparse" else None,
                score=raw_score,
                score_source=source,
                sources=[source],
            )
        )
        if len(results) >= top_k:
            break
    return results


def reciprocal_rank_fusion(
    dense_hits: Sequence[dict[str, Any]],
    sparse_hits: Sequence[dict[str, Any]],
    *,
    rrf_k: int = 60,
    top_k: int = 20,
) -> list[RetrievedChunk]:
    """Fuse dense and sparse BM25 rankings using Reciprocal Rank Fusion (RRF).

    ``RRF(d) = sum(1 / (rrf_k + rank_i(d)))`` with 1-based ranks.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive.")
    if top_k <= 0:
        return []

    accum: dict[ChunkKey, dict[str, Any]] = {}

    def _add_list(hits: Sequence[dict[str, Any]], source: str) -> None:
        seen_in_list: set[ChunkKey] = set()
        rank = 0
        for match in hits:
            key, fields = _match_to_chunk_fields(match)
            if key in seen_in_list:
                continue
            seen_in_list.add(key)
            rank += 1
            raw_score = float(match.get("score", 0.0))
            contribution = 1.0 / (rrf_k + rank)

            entry = accum.get(key)
            if entry is None:
                entry = {
                    "fields": fields,
                    "dense_score": None,
                    "sparse_score": None,
                    "rrf_score": 0.0,
                    "best_rank": rank,
                    "sources": [],
                }
                accum[key] = entry

            entry["rrf_score"] += contribution
            entry["best_rank"] = min(entry["best_rank"], rank)
            if source not in entry["sources"]:
                entry["sources"].append(source)
            if source == "dense":
                entry["dense_score"] = raw_score
            elif source == "sparse":
                entry["sparse_score"] = raw_score

    _add_list(dense_hits, "dense")
    _add_list(sparse_hits, "sparse")

    ordered = sorted(
        accum.values(),
        key=lambda e: (-e["rrf_score"], e["best_rank"], e["fields"]["chunk_id"]),
    )

    return [
        RetrievedChunk(
            **entry["fields"],
            dense_score=entry["dense_score"],
            sparse_score=entry["sparse_score"],
            rrf_score=entry["rrf_score"],
            score=entry["rrf_score"],
            score_source="rrf",
            sources=entry["sources"],
        )
        for entry in ordered[:top_k]
    ]


def group_chunks_by_page(chunks: Sequence[RetrievedChunk]) -> list[PageGroup]:
    """Group retrieved chunks by ``(doc_id, page_number)``, ordered by descending max score."""
    buckets: OrderedDict[tuple[str, int], list[RetrievedChunk]] = OrderedDict()
    for chunk in chunks:
        key = (chunk.doc_id, chunk.page_number)
        buckets.setdefault(key, []).append(chunk)

    groups: list[PageGroup] = []
    for (doc_id, page_number), page_chunks in buckets.items():
        has_chart = any(
            c.element_type in {"chart", "cropped_chart"} or detect_visual_elements(c.text)[1]
            for c in page_chunks
        )
        groups.append(
            PageGroup(
                doc_id=doc_id,
                filename=page_chunks[0].filename,
                page_number=page_number,
                chunks=page_chunks,
                max_score=max(c.score for c in page_chunks),
                has_chart=has_chart,
            )
        )

    groups.sort(key=lambda g: -g.max_score)
    return groups

