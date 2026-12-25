"""Smoke test script: parse a synthetic public table page in markdown, html, and json.

Usage:
    uv run python scripts/smoke_reader.py
"""

from __future__ import annotations

import asyncio
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Ensure repository root is importable when invoked as `python scripts/smoke_reader.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.app.core.logging import configure_logging, get_logger  # noqa: E402
from backend.app.core.reader import ParseFormat, get_reader  # noqa: E402
from backend.app.core.settings import get_settings  # noqa: E402

logger = get_logger(__name__)


def build_sample_table_page() -> bytes:
    """Render a clean synthetic public document page containing a table as PNG bytes."""
    width, height = 1000, 620
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    try:
        title_font = ImageFont.truetype("arial.ttf", 28)
        body_font = ImageFont.truetype("arial.ttf", 20)
        header_font = ImageFont.truetype("arialbd.ttf", 20)
    except OSError:
        title_font = ImageFont.load_default()
        body_font = ImageFont.load_default()
        header_font = ImageFont.load_default()

    draw.text(
        (60, 40),
        "Public Renewable Energy Capacity Summary (Synthetic Sample)",
        fill=(15, 23, 42),
        font=title_font,
    )
    draw.text(
        (60, 92),
        "Table 1: Installed capacity by source (GW) — illustrative public dataset.",
        fill=(71, 85, 105),
        font=body_font,
    )

    col_x = [60, 340, 560, 760, 940]
    row_y = [150, 210, 270, 330, 390, 450]

    rows = [
        ["Source", "FY 2023 (GW)", "FY 2024 (GW)", "YoY Change"],
        ["Solar Power", "66.8", "81.8", "+22.5%"],
        ["Wind Power", "42.6", "45.9", "+7.7%"],
        ["Hydro (Large)", "46.9", "47.0", "+0.2%"],
        ["Bio-Power", "10.8", "11.0", "+1.9%"],
    ]

    # Header background
    draw.rectangle([col_x[0], row_y[0], col_x[-1], row_y[1]], fill=(226, 232, 240))

    # Draw grid lines
    for y in row_y:
        draw.line([(col_x[0], y), (col_x[-1], y)], fill=(51, 65, 85), width=2)
    for x in col_x:
        draw.line([(x, row_y[0]), (x, row_y[-1])], fill=(51, 65, 85), width=2)

    # Render cell text
    for r_idx, row in enumerate(rows):
        font = header_font if r_idx == 0 else body_font
        for c_idx, cell in enumerate(row):
            draw.text((col_x[c_idx] + 14, row_y[r_idx] + 18), cell, fill=(15, 23, 42), font=font)

    draw.text(
        (60, 500),
        "Note: Synthetic table generated purely for reader pipeline smoke testing.",
        fill=(100, 116, 139),
        font=body_font,
    )

    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


async def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    reader = get_reader(settings)
    sample_png = build_sample_table_page()
    formats: list[ParseFormat] = ["markdown", "html", "json"]

    logger.info(
        "smoke_reader_started",
        provider=reader.provider,
        model=reader.model,
        formats=formats,
        sample_bytes=len(sample_png),
    )

    for fmt in formats:
        result = await reader.parse_page(sample_png, format=fmt)
        logger.info(
            "smoke_reader_result",
            format=fmt,
            provider=result.provider,
            model=result.model,
            latency_ms=result.latency_ms,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            total_tokens=result.total_tokens,
            truncated=result.truncated,
            text_chars=len(result.text),
        )
        print(f"\n{'=' * 72}")
        print(
            f"FORMAT={fmt} | provider={result.provider} | model={result.model} | "
            f"latency_ms={result.latency_ms} | tokens={result.total_tokens} | "
            f"truncated={result.truncated}"
        )
        print("=" * 72)
        print(result.text)


if __name__ == "__main__":
    asyncio.run(main())
