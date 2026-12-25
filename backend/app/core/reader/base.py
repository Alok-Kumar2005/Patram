"""Unified async document reader interface and result models."""

from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

ParseFormat = Literal["markdown", "html", "json"]
ProviderName = Literal["gemini", "patram_api", "patram_modal"]
ImageInput = bytes | Path | str


class ReaderResult(BaseModel):
    """Normalized output returned by every document reader provider."""

    model_config = ConfigDict(frozen=True)

    text: str
    provider: ProviderName
    model: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    truncated: bool = False
    format: ParseFormat | None = None


def _detect_image_mime(data: bytes, path_hint: str | None = None) -> str:
    """Detect common image MIME types from magic bytes or filename suffix."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if path_hint:
        suffix = Path(path_hint).suffix.lower()
        if suffix in {".jpg", ".jpeg"}:
            return "image/jpeg"
        if suffix == ".webp":
            return "image/webp"
    return "image/png"


def encode_image_to_data_url(image: ImageInput) -> str:
    """Convert raw bytes, a local image path, or an existing data URL into a data URL."""
    if isinstance(image, str):
        if image.startswith("data:image/"):
            return image
        image_path = Path(image)
        data = image_path.read_bytes()
        mime = _detect_image_mime(data, str(image_path))
    elif isinstance(image, Path):
        data = image.read_bytes()
        mime = _detect_image_mime(data, str(image))
    elif isinstance(image, (bytes, bytearray)):
        data = bytes(image)
        mime = _detect_image_mime(data)
    else:
        raise TypeError(f"Unsupported image input type: {type(image).__name__}")

    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{encoded}"


class DocumentReader(ABC):
    """Async interface implemented by all document reading providers."""

    provider: ProviderName
    model: str

    @abstractmethod
    async def parse_page(
        self,
        image: ImageInput,
        format: ParseFormat = "markdown",
    ) -> ReaderResult:
        """Transcribe a full document page into markdown, html, or json."""

    @abstractmethod
    async def parse_region(
        self,
        image: ImageInput,
        instruction: str,
    ) -> ReaderResult:
        """Parse or extract content from a page/region image following an instruction."""

    @abstractmethod
    async def ask_page(
        self,
        image: ImageInput,
        question: str,
    ) -> ReaderResult:
        """Answer a question grounded strictly in the provided page image."""

