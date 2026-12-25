"""Pure async retrieval and grounded QA library shared by the agent and eval scripts."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from langchain_core.documents import Document

from backend.app.core.embeddings import get_embedder
from backend.app.core.logging import get_logger
from backend.app.core.reader.base import DocumentReader, ImageInput
from backend.app.core.rerank import CohereReranker, get_reranker
from backend.app.core.settings import Settings, get_settings
from backend.app.retrieval.citations import parse_llm_answer_json, validate_citations
from backend.app.retrieval.fusion import (
    build_metadata_filter,
    group_chunks_by_page,
    normalize_single_mode_hits,
    reciprocal_rank_fusion,
)
from backend.app.retrieval.language import detect_language, translate_query_to_english
from backend.app.retrieval.llm import LLMClient, get_llm_client
from backend.app.retrieval.pinecone_store import SparseBM25Encoder, VectorStore, get_vector_store
from backend.app.retrieval.prompts import build_answer_system_prompt, build_answer_user_prompt
from backend.app.retrieval.schemas import (
    NOT_FOUND_TEXT,
    AnswerResult,
    PageGroup,
    RetrievalConfig,
    RetrievalResult,
    RetrievedChunk,
)

logger = get_logger(__name__)

PageImageLoader = Callable[[str, str, int], Awaitable[ImageInput | None]]


class DenseQueryEmbedder(Protocol):
    """Minimal async query embedding contract."""

    async def aembed_query(self, text: str) -> list[float]: ...


class SparseQueryEncoder(Protocol):
    """Minimal async sparse BM25 query encoding contract."""

    async def aencode_query(self, text: str) -> dict[str, list[Any]]: ...


@dataclass
class RetrievalDependencies:
    """Injected async dependencies for retrieval and answering (easy to fake in tests)."""

    vector_store: VectorStore
    embedder: DenseQueryEmbedder
    sparse_encoder: SparseQueryEncoder
    reranker: CohereReranker
    llm_client: LLMClient
    reader: DocumentReader | None = None
    page_image_loader: PageImageLoader | None = None


def build_default_dependencies(settings: Settings | None = None) -> RetrievalDependencies:
    """Construct default production dependencies from environment settings."""
    cfg = settings or get_settings()
    return RetrievalDependencies(
        vector_store=get_vector_store(cfg),
        embedder=get_embedder(cfg),
        sparse_encoder=SparseBM25Encoder(model_name=cfg.sparse_bm25_model),
        reranker=get_reranker(cfg),
        llm_client=get_llm_client(cfg),
        reader=None,
        page_image_loader=None,
    )


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 2)


def _chunks_to_documents(chunks: Sequence[RetrievedChunk]) -> list[Document]:
    docs: list[Document] = []
    for idx, chunk in enumerate(chunks):
        docs.append(
            Document(
                page_content=chunk.text,
                metadata={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "filename": chunk.filename,
                    "page_number": chunk.page_number,
                    "idx": idx,
                },
            )
        )
    return docs


def _apply_rerank_results(
    candidates: Sequence[RetrievedChunk],
    reranked_docs: Sequence[Document],
    *,
    top_n: int,
) -> tuple[list[RetrievedChunk], bool]:
    """Attach Cohere relevance scores back onto RetrievedChunk objects.

    Returns ``(chunks, rerank_applied)`` where ``rerank_applied`` is True only if
    the reranker actually returned ``relevance_score`` metadata.
    """
    by_key: dict[tuple[str, int, str], RetrievedChunk] = {
        (c.doc_id, c.page_number, c.chunk_id): c for c in candidates
    }
    by_chunk_id: dict[str, RetrievedChunk] = {c.chunk_id: c for c in candidates}

    saw_relevance_score = False
    merged: list[RetrievedChunk] = []
    seen_keys: set[tuple[str, int, str]] = set()

    for doc in reranked_docs:
        meta = doc.metadata or {}
        doc_id = str(meta.get("doc_id", ""))
        page_number = int(meta.get("page_number", 0))
        chunk_id = str(meta.get("chunk_id", ""))
        key = (doc_id, page_number, chunk_id)

        original = by_key.get(key) or by_chunk_id.get(chunk_id)
        if original is None:
            idx = meta.get("idx")
            if isinstance(idx, int) and 0 <= idx < len(candidates):
                original = candidates[idx]
        if original is None:
            continue

        canonical_key = (original.doc_id, original.page_number, original.chunk_id)
        if canonical_key in seen_keys:
            continue
        seen_keys.add(canonical_key)

        raw_rel = meta.get("relevance_score")
        if raw_rel is not None:
            saw_relevance_score = True
            rel_score = float(raw_rel)
            merged.append(
                original.model_copy(
                    update={
                        "rerank_score": rel_score,
                        "score": rel_score,
                        "score_source": "cohere_rerank",
                    }
                )
            )
        else:
            merged.append(original)

        if len(merged) >= top_n:
            break

    if not merged:
        return list(candidates[:top_n]), False

    return merged, saw_relevance_score


def _should_visual_check_group(
    group: PageGroup,
    *,
    best_score: float | None,
    weak_threshold: float,
) -> bool:
    if group.has_chart:
        return True
    return best_score is not None and best_score < weak_threshold


async def _run_visual_checks(
    *,
    collection: str,
    query: str,
    page_groups: list[PageGroup],
    config: RetrievalConfig,
    deps: RetrievalDependencies,
    best_score: float | None,
) -> tuple[list[PageGroup], list[tuple[str, int]]]:
    if (
        not config.visual_check
        or deps.reader is None
        or deps.page_image_loader is None
        or not page_groups
    ):
        return page_groups, []

    targets = [
        idx
        for idx, group in enumerate(page_groups)
        if _should_visual_check_group(
            group,
            best_score=best_score,
            weak_threshold=config.visual_check_weak_score_threshold,
        )
    ][: config.visual_check_max_pages]

    if not targets:
        return page_groups, []

    updated = list(page_groups)
    checked_pages: list[tuple[str, int]] = []

    async def _check_one(idx: int) -> tuple[int, str | None, tuple[str, int] | None]:
        group = page_groups[idx]
        try:
            image = await deps.page_image_loader(collection, group.doc_id, group.page_number)
            if image is None:
                return idx, None, None
            result = await deps.reader.ask_page(image, query)
            text = result.text.strip()
            if not text:
                return idx, None, None
            return idx, text, (group.doc_id, group.page_number)
        except Exception as exc:
            logger.warning(
                "visual_check_failed",
                collection=collection,
                doc_id=group.doc_id,
                page_number=group.page_number,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            return idx, None, None

    outcomes = await asyncio.gather(*(_check_one(idx) for idx in targets))
    for idx, note, page_ref in outcomes:
        if note is not None and page_ref is not None:
            updated[idx] = updated[idx].model_copy(update={"visual_check_text": note})
            checked_pages.append(page_ref)

    return updated, checked_pages


async def retrieve(
    collection: str,
    query: str,
    config: RetrievalConfig | None = None,
    *,
    deps: RetrievalDependencies | None = None,
) -> RetrievalResult:
    """Retrieve the top ``rerank_top_n`` chunks for a query, grouped by page.

    Pipeline:
    1. Detect Indian language; optionally translate to English for BM25 ONLY.
    2. Dense / sparse / hybrid (RRF top ``retrieve_k``) search with optional metadata filters.
    3. Optional Cohere rerank of ``retrieve_k`` candidates down to ``rerank_top_n``.
    4. Group ONLY those ``rerank_top_n`` chunks by page.
    5. Optional visual check via ``reader.ask_page`` on weak-evidence or chart pages.
    """
    t_total = time.perf_counter()
    cfg = config or RetrievalConfig.from_settings()
    resolved_deps = deps or build_default_dependencies()
    latencies: dict[str, float] = {}

    clean_query = query.strip()
    if not clean_query:
        return RetrievalResult(
            collection=collection,
            query=query,
            config=cfg,
            chunks=[],
            page_groups=[],
            latencies_ms={"total_retrieve_ms": _elapsed_ms(t_total)},
        )

    # Step 1: language detection & optional translation for BM25
    t_lang = time.perf_counter()
    if cfg.mode in {"sparse", "hybrid"}:
        bm25_query, detected_lang, translated = await translate_query_to_english(
            clean_query,
            resolved_deps.llm_client,
            enabled=cfg.translate_query,
        )
    else:
        detected_lang, _ = detect_language(clean_query)
        bm25_query = clean_query
        translated = False
    latencies["translate_ms"] = _elapsed_ms(t_lang)

    english_query = bm25_query if translated else None
    metadata_filter = build_metadata_filter(
        chunk_strategy=cfg.chunk_strategy,
        parse_format=cfg.parse_format,
    )

    # Step 2: dense and/or sparse retrieval
    async def _run_dense() -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        query_vec = await resolved_deps.embedder.aembed_query(clean_query)
        hits = await resolved_deps.vector_store.query_dense(
            collection=collection,
            vector=query_vec,
            top_k=cfg.retrieve_k,
            metadata_filter=metadata_filter,
        )
        latencies["dense_ms"] = _elapsed_ms(t0)
        return hits

    async def _run_sparse() -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        sparse_vec = await resolved_deps.sparse_encoder.aencode_query(bm25_query)
        hits = await resolved_deps.vector_store.query_sparse(
            collection=collection,
            sparse_vector=sparse_vec,
            top_k=cfg.retrieve_k,
            metadata_filter=metadata_filter,
        )
        latencies["sparse_ms"] = _elapsed_ms(t0)
        return hits

    dense_hits: list[dict[str, Any]] = []
    sparse_hits: list[dict[str, Any]] = []

    if cfg.mode == "dense":
        dense_hits = await _run_dense()
        candidates = normalize_single_mode_hits(
            dense_hits, source="dense", top_k=cfg.retrieve_k
        )
    elif cfg.mode == "sparse":
        sparse_hits = await _run_sparse()
        candidates = normalize_single_mode_hits(
            sparse_hits, source="sparse", top_k=cfg.retrieve_k
        )
    else:
        dense_hits, sparse_hits = await asyncio.gather(_run_dense(), _run_sparse())
        t_fuse = time.perf_counter()
        candidates = reciprocal_rank_fusion(
            dense_hits,
            sparse_hits,
            rrf_k=cfg.rrf_k,
            top_k=cfg.retrieve_k,
        )
        latencies["fusion_ms"] = _elapsed_ms(t_fuse)

    # Step 3: Cohere rerank (top retrieve_k -> rerank_top_n)
    rerank_applied = False
    best_rerank_score: float | None = None
    top_chunks: list[RetrievedChunk]

    if cfg.rerank and candidates:
        t_rerank = time.perf_counter()
        docs = _chunks_to_documents(candidates)
        reranked_docs = await resolved_deps.reranker.arerank(
            clean_query,
            docs,
            top_n=cfg.rerank_top_n,
        )
        top_chunks, rerank_applied = _apply_rerank_results(
            candidates,
            reranked_docs,
            top_n=cfg.rerank_top_n,
        )
        latencies["rerank_ms"] = _elapsed_ms(t_rerank)
        if rerank_applied:
            scores = [c.rerank_score for c in top_chunks if c.rerank_score is not None]
            best_rerank_score = max(scores) if scores else None
    else:
        top_chunks = list(candidates[: cfg.rerank_top_n])

    # Strictly cap: ONLY these rerank_top_n chunks go to the agent & evaluator.
    top_chunks = top_chunks[: cfg.rerank_top_n]

    # Step 4: group by page
    t_group = time.perf_counter()
    page_groups = group_chunks_by_page(top_chunks)
    latencies["group_ms"] = _elapsed_ms(t_group)

    # Step 5: optional visual check on weak-evidence or chart pages
    checked_pages: list[tuple[str, int]] = []
    if cfg.visual_check and page_groups:
        t_vis = time.perf_counter()
        page_groups, checked_pages = await _run_visual_checks(
            collection=collection,
            query=clean_query,
            page_groups=page_groups,
            config=cfg,
            deps=resolved_deps,
            best_score=best_rerank_score,
        )
        latencies["visual_check_ms"] = _elapsed_ms(t_vis)

    latencies["total_retrieve_ms"] = _elapsed_ms(t_total)

    logger.info(
        "retrieval_completed",
        collection=collection,
        mode=cfg.mode,
        rerank_requested=cfg.rerank,
        rerank_applied=rerank_applied,
        candidates=len(candidates),
        returned_chunks=len(top_chunks),
        page_groups=len(page_groups),
        best_rerank_score=best_rerank_score,
        detected_language=detected_lang,
        translated=translated,
        visual_checked_count=len(checked_pages),
        total_retrieve_ms=latencies["total_retrieve_ms"],
    )

    return RetrievalResult(
        collection=collection,
        query=clean_query,
        english_query=english_query,
        detected_language=detected_lang,
        translated=translated,
        config=cfg,
        chunks=top_chunks,
        page_groups=page_groups,
        best_rerank_score=best_rerank_score,
        rerank_applied=rerank_applied,
        visual_checked_pages=checked_pages,
        latencies_ms=latencies,
    )


async def answer(
    collection: str,
    query: str,
    config: RetrievalConfig | None = None,
    *,
    deps: RetrievalDependencies | None = None,
) -> AnswerResult:
    """Retrieve context and produce a strictly grounded, citation-validated answer.

    Two-layer abstention:
    1. If no chunks are retrieved OR the best Cohere rerank score is below
       ``config.rerank_score_threshold``, return ``NOT_FOUND``.
    2. The answer prompt allows only the retrieved context (treated as untrusted data)
       and requires ``NOT_FOUND`` when unsupported. Any answer with zero valid citations
       pointing to retrieved pages is converted to ``NOT_FOUND``.
    """
    t_total = time.perf_counter()
    cfg = config or RetrievalConfig.from_settings()
    resolved_deps = deps or build_default_dependencies()

    retrieval = await retrieve(collection, query, cfg, deps=resolved_deps)
    latencies = dict(retrieval.latencies_ms)

    def _abstain(reason: Any) -> AnswerResult:
        latencies["total_ms"] = _elapsed_ms(t_total)
        logger.info(
            "answer_abstained",
            collection=collection,
            reason=reason,
            best_rerank_score=retrieval.best_rerank_score,
            threshold=cfg.rerank_score_threshold,
            retrieved_count=len(retrieval.chunks),
        )
        return AnswerResult(
            answer=NOT_FOUND_TEXT,
            not_found=True,
            not_found_reason=reason,
            citations=[],
            retrieved_chunks=retrieval.chunks,
            page_groups=retrieval.page_groups,
            latencies_ms=latencies,
            query=retrieval.query,
            english_query=retrieval.english_query,
            detected_language=retrieval.detected_language,
            visual_checked_pages=retrieval.visual_checked_pages,
        )

    # Layer 1 abstention: empty retrieval or Cohere rerank score below threshold
    if not retrieval.chunks:
        return _abstain("no_chunks")

    if retrieval.rerank_applied and (
        retrieval.best_rerank_score is None
        or retrieval.best_rerank_score < cfg.rerank_score_threshold
    ):
        return _abstain("low_rerank_score")

    # Layer 2 abstention + grounded answering (untrusted document boundary)
    t_llm = time.perf_counter()
    system_prompt = build_answer_system_prompt(language_code=retrieval.detected_language)
    user_prompt = build_answer_user_prompt(retrieval.query, retrieval.page_groups)
    raw_response = await resolved_deps.llm_client.acomplete(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
    )
    latencies["llm_answer_ms"] = _elapsed_ms(t_llm)

    t_val = time.perf_counter()
    parsed = parse_llm_answer_json(raw_response)
    if parsed.not_found:
        latencies["validate_ms"] = _elapsed_ms(t_val)
        return _abstain("llm_abstained")

    valid_citations = validate_citations(parsed.raw_citations, retrieval.chunks)
    latencies["validate_ms"] = _elapsed_ms(t_val)

    if not valid_citations:
        return _abstain("no_valid_citations")

    latencies["total_ms"] = _elapsed_ms(t_total)
    return AnswerResult(
        answer=parsed.answer,
        not_found=False,
        not_found_reason=None,
        citations=valid_citations,
        retrieved_chunks=retrieval.chunks,
        page_groups=retrieval.page_groups,
        latencies_ms=latencies,
        query=retrieval.query,
        english_query=retrieval.english_query,
        detected_language=retrieval.detected_language,
        visual_checked_pages=retrieval.visual_checked_pages,
    )

