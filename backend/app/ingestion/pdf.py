"""PDF validation and page rendering via pypdfium2 + Pillow."""

from __future__ import annotations

import asyncio
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

_PDF_MAGIC = b"%PDF-"
_ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
    "",
}


class PdfValidationError(ValueError):
    """Raised when an uploaded file fails PDF type, size, or page-count checks."""


@dataclass(frozen=True)
class RenderedPage:
    """Single rendered PDF page with full PNG for the reader and JPEG preview for citations."""

    page_number: int  # 1-based
    png_bytes: bytes
    preview_jpeg: bytes
    width: int
    height: int


def compute_sha256(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of raw file bytes."""
    return hashlib.sha256(data).hexdigest()


def _count_pages_sync(pdf_bytes: bytes) -> int:
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        return len(doc)
    finally:
        doc.close()


def validate_pdf_sync(
    data: bytes,
    *,
    filename: str,
    content_type: str | None = None,
    max_upload_mb: int = 25,
    max_pages: int = 50,
) -> int:
    """Validate PDF bytes synchronously and return the page count."""
    suffix = Path(filename or "").suffix.lower()
    if suffix != ".pdf":
        raise PdfValidationError(f"Only .pdf files are supported (got {suffix or 'no extension'}).")

    normalized_ct = (content_type or "").split(";", 1)[0].strip().lower()
    if normalized_ct not in _ALLOWED_CONTENT_TYPES:
        raise PdfValidationError(f"Unsupported content type: {normalized_ct!r}.")

    if not data:
        raise PdfValidationError("Uploaded PDF file is empty.")

    max_bytes = max_upload_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise PdfValidationError(
            f"PDF size ({len(data)} bytes) exceeds limit of {max_upload_mb} MB."
        )

    if not data.lstrip().startswith(_PDF_MAGIC):
        raise PdfValidationError("File does not have a valid PDF header.")

    try:
        page_count = _count_pages_sync(data)
    except Exception as exc:
        raise PdfValidationError(f"Unable to open PDF document: {exc}") from exc

    if page_count < 1:
        raise PdfValidationError("PDF document contains no pages.")

    if page_count > max_pages:
        raise PdfValidationError(
            f"PDF has {page_count} pages, exceeding MAX_PAGES={max_pages}."
        )

    return page_count


async def validate_pdf(
    data: bytes,
    *,
    filename: str,
    content_type: str | None = None,
    max_upload_mb: int = 25,
    max_pages: int = 50,
) -> int:
    """Async wrapper for PDF validation returning page count."""
    return await asyncio.to_thread(
        validate_pdf_sync,
        data,
        filename=filename,
        content_type=content_type,
        max_upload_mb=max_upload_mb,
        max_pages=max_pages,
    )


def _render_page_sync(
    pdf_bytes: bytes,
    page_number: int,
    *,
    dpi: int,
    preview_max_width: int,
    preview_jpeg_quality: int,
) -> RenderedPage:
    if page_number < 1:
        raise ValueError(f"page_number must be 1-based (>= 1), got {page_number}.")
    if dpi <= 0:
        raise ValueError(f"dpi must be positive, got {dpi}.")

    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        if page_number > len(doc):
            raise IndexError(
                f"Requested page {page_number}, but PDF has only {len(doc)} pages."
            )
        page = doc[page_number - 1]
        scale = dpi / 72.0
        bitmap = page.render(scale=scale)
        pil_image = bitmap.to_pil().convert("RGB")
        try:
            width, height = pil_image.size

            png_buffer = io.BytesIO()
            pil_image.save(png_buffer, format="PNG")
            png_bytes = png_buffer.getvalue()

            preview_img = pil_image
            if width > preview_max_width:
                ratio = preview_max_width / float(width)
                new_height = max(1, int(round(height * ratio)))
                preview_img = pil_image.resize(
                    (preview_max_width, new_height),
                    Image.Resampling.LANCZOS,
                )

            jpeg_buffer = io.BytesIO()
            preview_img.save(
                jpeg_buffer,
                format="JPEG",
                quality=preview_jpeg_quality,
                optimize=True,
            )
            preview_jpeg = jpeg_buffer.getvalue()

            return RenderedPage(
                page_number=page_number,
                png_bytes=png_bytes,
                preview_jpeg=preview_jpeg,
                width=width,
                height=height,
            )
        finally:
            pil_image.close()
    finally:
        doc.close()


async def render_page(
    pdf_bytes: bytes,
    page_number: int,
    *,
    dpi: int = 150,
    preview_max_width: int = 1024,
    preview_jpeg_quality: int = 70,
) -> RenderedPage:
    """Render a single 1-based PDF page off the event loop."""
    return await asyncio.to_thread(
        _render_page_sync,
        pdf_bytes,
        page_number,
        dpi=dpi,
        preview_max_width=preview_max_width,
        preview_jpeg_quality=preview_jpeg_quality,
    )

