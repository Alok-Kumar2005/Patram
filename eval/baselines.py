#!/usr/bin/env python
"""
Baseline reader implementations for comparison.

Baselines use identical chunking, retrieval, and LLM configuration,
changing only the document reader:

1. PyMuPDF text layer
2. Tesseract OCR on page images

This isolates the impact of the reader on end-to-end performance.
"""

import asyncio
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger()

# Try imports (may not be available in all environments)
try:
    import fitz  # PyMuPDF

    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False
    logger.warning("pymupdf_not_available", message="Install with: pip install PyMuPDF")

try:
    import pytesseract
    from PIL import Image

    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    logger.warning(
        "tesseract_not_available",
        message="Install with: pip install pytesseract pillow; and install Tesseract binary",
    )


# ============================================================================
# PyMuPDF Baseline
# ============================================================================


class PyMuPDFReader:
    """
    Baseline reader using PyMuPDF text layer extraction.

    Extracts text directly from PDF text layer without OCR or vision models.
    Fast but misses tables, charts, and scanned content.
    """

    def __init__(self):
        if not PYMUPDF_AVAILABLE:
            raise RuntimeError("PyMuPDF not available. Install with: pip install PyMuPDF")

    async def parse_page(
        self,
        pdf_path: Path,
        page_num: int,
        format: str = "markdown",
    ) -> dict[str, Any]:
        """
        Parse a single page using PyMuPDF text extraction.

        Args:
            pdf_path: Path to PDF file
            page_num: 0-indexed page number
            format: Output format (markdown | html | json)

        Returns:
            Dictionary with:
            - text: Extracted text
            - metadata: Page metadata
            - tables: Empty list (not supported)
            - images: Empty list (not supported)
        """
        logger.info("pymupdf_parse_page", pdf_path=str(pdf_path), page_num=page_num)

        # Run in thread pool since PyMuPDF is synchronous
        def _extract():
            doc = fitz.open(pdf_path)
            if page_num >= len(doc):
                raise ValueError(f"Page {page_num} out of range (doc has {len(doc)} pages)")

            page = doc.load_page(page_num)

            # Extract text
            if format == "markdown":
                text = page.get_text("markdown")
            elif format == "html":
                text = page.get_text("html")
            else:  # json or default
                text = page.get_text("text")

            # Get page metadata
            metadata = {
                "width": page.rect.width,
                "height": page.rect.height,
                "rotation": page.rotation,
            }

            doc.close()

            return {
                "text": text,
                "metadata": metadata,
                "tables": [],  # PyMuPDF text layer doesn't extract tables
                "images": [],
                "format": format,
                "reader": "pymupdf",
            }

        return await asyncio.to_thread(_extract)


# ============================================================================
# Tesseract OCR Baseline
# ============================================================================


class TesseractReader:
    """
    Baseline reader using Tesseract OCR on page images.

    Renders PDF pages to images and runs Tesseract OCR.
    Handles scanned documents but no table/chart understanding.
    """

    def __init__(self, dpi: int = 300, lang: str = "eng"):
        if not TESSERACT_AVAILABLE:
            raise RuntimeError(
                "Tesseract not available. Install with: pip install pytesseract pillow; "
                "and install Tesseract binary from https://github.com/tesseract-ocr/tesseract"
            )
        if not PYMUPDF_AVAILABLE:
            raise RuntimeError(
                "PyMuPDF needed for rendering. Install with: pip install PyMuPDF"
            )

        self.dpi = dpi
        self.lang = lang

    async def parse_page(
        self,
        pdf_path: Path,
        page_num: int,
        format: str = "markdown",
    ) -> dict[str, Any]:
        """
        Parse a single page using Tesseract OCR.

        Args:
            pdf_path: Path to PDF file
            page_num: 0-indexed page number
            format: Output format (always returns plain text from OCR)

        Returns:
            Dictionary with:
            - text: OCR text
            - metadata: Page metadata
            - tables: Empty list (not supported)
            - images: Empty list (not supported)
        """
        logger.info(
            "tesseract_parse_page",
            pdf_path=str(pdf_path),
            page_num=page_num,
            dpi=self.dpi,
        )

        # Run in thread pool
        def _extract():
            # Render PDF page to image
            doc = fitz.open(pdf_path)
            if page_num >= len(doc):
                raise ValueError(f"Page {page_num} out of range (doc has {len(doc)} pages)")

            page = doc.load_page(page_num)

            # Render at specified DPI
            zoom = self.dpi / 72.0  # 72 DPI is default
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat)

            # Convert to PIL Image
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))

            # Run OCR
            ocr_text = pytesseract.image_to_string(img, lang=self.lang)

            # Get page metadata
            metadata = {
                "width": page.rect.width,
                "height": page.rect.height,
                "rotation": page.rotation,
                "dpi": self.dpi,
            }

            doc.close()

            # Format as markdown if requested (simple paragraph breaks)
            if format == "markdown":
                # Add paragraph breaks on double newlines
                text = "\n\n".join(
                    para.strip() for para in ocr_text.split("\n\n") if para.strip()
                )
            else:
                text = ocr_text

            return {
                "text": text,
                "metadata": metadata,
                "tables": [],  # Tesseract doesn't extract table structure
                "images": [],
                "format": format,
                "reader": "tesseract",
                "ocr_confidence": None,  # Could extract with image_to_data
            }

        # Import io here (only needed if Tesseract is used)
        import io

        return await asyncio.to_thread(_extract)


# ============================================================================
# Baseline Factory
# ============================================================================


def get_baseline_reader(baseline: str, **kwargs) -> PyMuPDFReader | TesseractReader:
    """
    Get baseline reader by name.

    Args:
        baseline: "pymupdf" or "tesseract"
        **kwargs: Additional reader-specific arguments

    Returns:
        Baseline reader instance
    """
    if baseline == "pymupdf":
        return PyMuPDFReader()
    elif baseline == "tesseract":
        dpi = kwargs.get("dpi", 300)
        lang = kwargs.get("lang", "eng")
        return TesseractReader(dpi=dpi, lang=lang)
    else:
        raise ValueError(f"Unknown baseline: {baseline}")


# ============================================================================
# Comparison Utilities
# ============================================================================


def compare_baseline_to_patram(
    baseline_results: dict[str, Any],
    patram_results: dict[str, Any],
) -> dict[str, Any]:
    """
    Compare baseline results to Patram results.

    Returns dictionary with deltas and analysis.
    """
    comparison = {
        "baseline": baseline_results.get("config", {}).get("reader", "unknown"),
        "metrics": {},
    }

    # Compare key metrics
    metrics_to_compare = [
        "avg_exact_match",
        "avg_anls",
        "avg_doc_recall_at_3",
        "avg_page_recall_at_3",
        "avg_citation_f1",
        "false_answer_rate",
        "avg_latency_per_query",
    ]

    for metric in metrics_to_compare:
        baseline_val = baseline_results.get(metric, 0.0)
        patram_val = patram_results.get(metric, 0.0)

        delta = patram_val - baseline_val
        relative_delta = (delta / baseline_val * 100) if baseline_val > 0 else 0.0

        comparison["metrics"][metric] = {
            "baseline": baseline_val,
            "patram": patram_val,
            "delta": delta,
            "relative_delta_pct": relative_delta,
        }

    return comparison


def print_baseline_comparison(comparison: dict[str, Any]) -> None:
    """Print baseline comparison table."""
    print("\n" + "=" * 100)
    print(f"BASELINE COMPARISON: {comparison['baseline']} vs Patram")
    print("=" * 100)

    print(f"\n{'Metric':<30} {'Baseline':>12} {'Patram':>12} {'Delta':>12} {'Rel. Delta':>12}")
    print("-" * 100)

    for metric, values in comparison["metrics"].items():
        baseline_val = values["baseline"]
        patram_val = values["patram"]
        delta = values["delta"]
        rel_delta = values["relative_delta_pct"]

        # Format based on metric type
        if "latency" in metric or "time" in metric:
            # Seconds
            print(
                f"{metric:<30} {baseline_val:>10.2f}s {patram_val:>10.2f}s "
                f"{delta:>+10.2f}s {rel_delta:>+10.1f}%"
            )
        else:
            # Scores
            print(
                f"{metric:<30} {baseline_val:>12.4f} {patram_val:>12.4f} "
                f"{delta:>+12.4f} {rel_delta:>+10.1f}%"
            )

    print("=" * 100 + "\n")
