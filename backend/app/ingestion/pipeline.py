"""End-to-end document ingestion pipeline: render -> parse -> chunk -> embed -> upsert."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from backend.app.core.logging import get_logger
from backend.app.core.reader.base import DocumentReader, ParseFormat
from backend.app.core.settings import Settings
from backend.app.db.models import DocumentRecord
from backend.app.db.repository import StoreRepository
from backend.app.ingestion.cache import ParseCache
from backend.app.ingestion.chunking import (
    Chunk,
    ChunkContext,
    ChunkStrategyName,
    detect_visual_elements,
    get_chunker,
)
from backend.app.ingestion.pdf import render_page
from backend.app.retrieval.pinecone_store import VectorStore

logger = get_logger(__name__)

_TABLE_REGION_INSTRUCTION = (
    "Extract ONLY the tables on this page accurately in clean Markdown pipe format. "
    "Preserve all headers, units, footnotes, and numeric values."
)
_CHART_REGION_INSTRUCTION = (
    "Extract ONLY the charts, graphs, or figures on this page with exact titles, "
    "axis labels, legends, and visible data values."
)


class DenseEmbedder(Protocol):
    async def aembed_documents(self, texts: list[str]) -> list[list[float]]: ...


class SparseEncoder(Protocol):
    async def aencode_documents(self, texts: list[str]) -> list[dict[str, list[object]]]: ...


@dataclass
class IngestionDependencies:
    reader: DocumentReader
    embedder: DenseEmbedder
    sparse_encoder: SparseEncoder
    vector_store: VectorStore
    repository: StoreRepository
    parse_cache: ParseCache
    settings: Settings


async def _extract_cropped_element_chunks(
    *,
    deps: IngestionDependencies,
    png_bytes: bytes,
    parsed_text: str,
    context: ChunkContext,
    strategy: ChunkStrategyName,
) -> list[Chunk]:
    """Optional cropped/region parsing for pages containing tables or charts."""
    if not deps.settings.cropped_parsing_enabled:
        return []

    has_table, has_chart = detect_visual_elements(parsed_text)
    extra_chunks: list[Chunk] = []

    if has_table:
        try:
            table_res = await deps.reader.parse_region(png_bytes, _TABLE_REGION_INSTRUCTION)
            if table_res.text.strip():
                extra_chunks.append(
                    Chunk(
                        collection=context.collection,
                        doc_id=context.doc_id,
                        filename=context.filename,
                        page_number=context.page_number,
                        chunk_id=f"{context.doc_id}:p{context.page_number}:cropped_table:0",
                        element_type="cropped_table",
                        format=context.format,
                        strategy=strategy,
                        text=table_res.text.strip(),
                    )
                )
        except Exception as exc:
            logger.warning(
                "cropped_table_parse_failed",
                doc_id=context.doc_id,
                page_number=context.page_number,
                error=str(exc),
            )

    if has_chart:
        try:
            chart_res = await deps.reader.parse_region(png_bytes, _CHART_REGION_INSTRUCTION)
            if chart_res.text.strip():
                extra_chunks.append(
                    Chunk(
                        collection=context.collection,
                        doc_id=context.doc_id,
                        filename=context.filename,
                        page_number=context.page_number,
                        chunk_id=f"{context.doc_id}:p{context.page_number}:cropped_chart:0",
                        element_type="cropped_chart",
                        format=context.format,
                        strategy=strategy,
                        text=chart_res.text.strip(),
                    )
                )
        except Exception as exc:
            logger.warning(
                "cropped_chart_parse_failed",
                doc_id=context.doc_id,
                page_number=context.page_number,
                error=str(exc),
            )

    return extra_chunks


async def ingest_document(
    *,
    deps: IngestionDependencies,
    document: DocumentRecord,
    collection: str,
    pdf_bytes: bytes,
) -> DocumentRecord:
    """Run per-page ingestion for one document, isolating single-page failures."""
    cfg = deps.settings
    doc_id = str(document.id)
    parse_format: ParseFormat = document.parse_format  # type: ignore[assignment]
    strategy: ChunkStrategyName = document.chunk_strategy  # type: ignore[assignment]
    chunker = get_chunker(
        strategy,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )

    total_pages = document.page_count
    processed_pages = 0
    failed_pages = 0
    page_errors: list[str] = []

    await deps.repository.update_document_status(
        document.id,
        status="processing",
        processed_pages=0,
        failed_pages=0,
        progress=0.0,
        error=None,
    )

    logger.info(
        "ingestion_started",
        doc_id=doc_id,
        chat_id=str(document.chat_id),
        collection=collection,
        filename=document.filename,
        page_count=total_pages,
        reader_provider=deps.reader.provider,
        reader_model=deps.reader.model,
        parse_format=parse_format,
        strategy=strategy,
        dpi=document.dpi,
    )

    for page_number in range(1, total_pages + 1):
        preview_jpeg: bytes | None = None
        try:
            rendered = await render_page(
                pdf_bytes,
                page_number,
                dpi=document.dpi,
                preview_max_width=cfg.preview_max_width,
                preview_jpeg_quality=cfg.preview_jpeg_quality,
            )
            preview_jpeg = rendered.preview_jpeg

            cached = await deps.parse_cache.get(
                file_sha256=document.file_sha256,
                page_number=page_number,
                format=parse_format,
                provider=deps.reader.provider,
                model=deps.reader.model,
                prompt_version=cfg.parse_prompt_version,
                dpi=document.dpi,
            )
            if cached is not None:
                parsed_text = cached.text
                logger.debug(
                    "parse_cache_hit",
                    doc_id=doc_id,
                    page_number=page_number,
                    source=cached.source,
                )
            else:
                result = await deps.reader.parse_page(rendered.png_bytes, format=parse_format)
                parsed_text = result.text
                await deps.parse_cache.put(
                    file_sha256=document.file_sha256,
                    page_number=page_number,
                    format=parse_format,
                    provider=result.provider,
                    model=result.model,
                    prompt_version=cfg.parse_prompt_version,
                    dpi=document.dpi,
                    parsed_text=parsed_text,
                    latency_ms=result.latency_ms,
                )

            await deps.repository.upsert_page(
                document_id=document.id,
                chat_id=document.chat_id,
                page_number=page_number,
                parsed_text=parsed_text,
                preview_jpeg=preview_jpeg,
                status="completed",
                error=None,
            )

            ctx = ChunkContext(
                collection=collection,
                doc_id=doc_id,
                filename=document.filename,
                page_number=page_number,
                format=parse_format,
            )
            chunks = chunker.chunk(parsed_text, ctx)
            extra_chunks = await _extract_cropped_element_chunks(
                deps=deps,
                png_bytes=rendered.png_bytes,
                parsed_text=parsed_text,
                context=ctx,
                strategy=strategy,
            )
            all_chunks = [*chunks, *extra_chunks]

            if all_chunks:
                texts = [c.text for c in all_chunks]
                dense_vectors = await deps.embedder.aembed_documents(texts)
                sparse_vectors = await deps.sparse_encoder.aencode_documents(texts)
                await deps.vector_store.upsert_chunks(
                    collection=collection,
                    chunks=all_chunks,
                    dense_vectors=dense_vectors,
                    sparse_vectors=sparse_vectors,
                )

            processed_pages += 1
        except Exception as exc:
            failed_pages += 1
            err_msg = f"page {page_number}: {exc}"
            page_errors.append(err_msg)
            logger.exception(
                "ingestion_page_failed",
                doc_id=doc_id,
                page_number=page_number,
                error=str(exc),
            )
            await deps.repository.upsert_page(
                document_id=document.id,
                chat_id=document.chat_id,
                page_number=page_number,
                parsed_text="",
                preview_jpeg=preview_jpeg,
                status="failed",
                error=str(exc),
            )

        done_count = processed_pages + failed_pages
        progress = round(done_count / float(max(1, total_pages)), 4)
        await deps.repository.update_document_status(
            document.id,
            status="processing",
            processed_pages=processed_pages,
            failed_pages=failed_pages,
            progress=progress,
            error="; ".join(page_errors) if page_errors else None,
        )

    final_status = "failed" if (total_pages > 0 and processed_pages == 0) else "completed"
    final_error = "; ".join(page_errors) if page_errors else None
    updated = await deps.repository.update_document_status(
        document.id,
        status=final_status,
        processed_pages=processed_pages,
        failed_pages=failed_pages,
        progress=1.0,
        error=final_error,
    )
    logger.info(
        "ingestion_finished",
        doc_id=doc_id,
        collection=collection,
        status=final_status,
        processed_pages=processed_pages,
        failed_pages=failed_pages,
    )
    return updated


def safe_uuid(value: str | UUID) -> UUID:
    return value if isinstance(value, UUID) else UUID(str(value))

