"""Typed configuration and result schemas for async retrieval and grounded QA."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.app.core.reader.base import ParseFormat
from backend.app.core.settings import Settings, get_settings
from backend.app.ingestion.chunking import ChunkStrategyName

RetrievalMode = Literal["dense", "sparse", "hybrid"]
ScoreSource = Literal["dense", "sparse", "rrf", "cohere_rerank"]
NotFoundReason = Literal[
    "no_chunks",
    "low_rerank_score",
    "llm_abstained",
    "no_valid_citations",
]

NOT_FOUND_TEXT = "NOT_FOUND"


class RetrievalConfig(BaseModel):
    """Per-call retrieval and answering switches shared by the agent and eval scripts."""

    model_config = ConfigDict(frozen=True)

    mode: RetrievalMode = "hybrid"
    rerank: bool = True
    retrieve_k: int = Field(default=20, ge=1)
    rerank_top_n: int = Field(default=5, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    rerank_score_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    chunk_strategy: ChunkStrategyName | None = None
    parse_format: ParseFormat | None = None
    translate_query: bool = True
    visual_check: bool = False
    visual_check_weak_score_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    visual_check_max_pages: int = Field(default=2, ge=1)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> RetrievalConfig:
        """Build a default RetrievalConfig from application settings."""
        cfg = settings or get_settings()
        return cls(
            mode=cfg.retrieval_mode,
            rerank=cfg.rerank_enabled,
            retrieve_k=cfg.retrieve_k,
            rerank_top_n=cfg.rerank_top_n,
            rrf_k=cfg.rrf_k,
            rerank_score_threshold=cfg.rerank_score_threshold,
            translate_query=cfg.translate_query_enabled,
            visual_check=cfg.visual_check_enabled,
            visual_check_weak_score_threshold=cfg.visual_check_weak_score_threshold,
            visual_check_max_pages=cfg.visual_check_max_pages,
        )


class RetrievedChunk(BaseModel):
    """A single retrieved chunk with full provenance and per-stage scoring metadata."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int  # 1-based
    element_type: str = "paragraph"
    text: str
    format: str = "markdown"
    strategy: str = "structure_aware"
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    score: float = 0.0
    score_source: ScoreSource = "rrf"
    sources: list[str] = Field(default_factory=list)


class PageGroup(BaseModel):
    """Retrieved chunks grouped by ``(doc_id, page_number)``."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    filename: str
    page_number: int  # 1-based
    chunks: list[RetrievedChunk]
    max_score: float
    has_chart: bool = False
    visual_check_text: str | None = None


class Citation(BaseModel):
    """Validated page-level citation attached to an answer."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    filename: str
    page: int  # 1-based
    snippet: str


class RetrievalResult(BaseModel):
    """Output of ``retrieve(collection, query, config)``."""

    model_config = ConfigDict(frozen=True)

    collection: str
    query: str
    english_query: str | None = None
    detected_language: str = "en"
    translated: bool = False
    config: RetrievalConfig
    chunks: list[RetrievedChunk]
    page_groups: list[PageGroup]
    best_rerank_score: float | None = None
    rerank_applied: bool = False
    visual_checked_pages: list[tuple[str, int]] = Field(default_factory=list)
    latencies_ms: dict[str, float] = Field(default_factory=dict)


class AnswerResult(BaseModel):
    """Output of ``answer(collection, query, config)``."""

    model_config = ConfigDict(frozen=True)

    answer: str
    not_found: bool
    not_found_reason: NotFoundReason | None = None
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    page_groups: list[PageGroup] = Field(default_factory=list)
    latencies_ms: dict[str, float] = Field(default_factory=dict)
    query: str = ""
    english_query: str | None = None
    detected_language: str = "en"
    visual_checked_pages: list[tuple[str, int]] = Field(default_factory=list)

