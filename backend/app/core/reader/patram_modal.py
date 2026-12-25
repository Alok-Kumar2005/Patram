"""Backup Modal-hosted Patram 1.5 reader stub (build only if explicitly requested).

Intended target when built:
- Model: ``bharatgenai/Patram1.5-7B`` (gated Hugging Face repo)
- Hardware: Modal L4 GPU
- Loading & decoding: ``trust_remote_code=True``, ``bfloat16``, greedy decoding,
  following the official model card exactly.
"""

from __future__ import annotations

from backend.app.core.reader.base import (
    DocumentReader,
    ImageInput,
    ParseFormat,
    ProviderName,
    ReaderResult,
)


class PatramModalReader(DocumentReader):
    """Backup reader client skeleton for ``bharatgenai/Patram1.5-7B`` on Modal L4."""

    provider: ProviderName = "patram_modal"

    def __init__(
        self,
        *,
        endpoint_url: str = "",
        model: str = "bharatgenai/Patram1.5-7B",
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
        max_concurrency: int = 2,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.max_concurrency = max_concurrency

    async def parse_page(
        self,
        image: ImageInput,
        format: ParseFormat = "markdown",
    ) -> ReaderResult:
        raise NotImplementedError(
            "PatramModalReader is a backup stub and is not built unless requested. "
            "When built, deploy bharatgenai/Patram1.5-7B on a Modal L4 per the model card."
        )

    async def parse_region(
        self,
        image: ImageInput,
        instruction: str,
    ) -> ReaderResult:
        raise NotImplementedError(
            "PatramModalReader is a backup stub and is not built unless requested."
        )

    async def ask_page(
        self,
        image: ImageInput,
        question: str,
    ) -> ReaderResult:
        raise NotImplementedError(
            "PatramModalReader is a backup stub and is not built unless requested."
        )

