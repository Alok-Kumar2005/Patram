"""DEV-ONLY Gemini vision reader routed through LiteLLM.

WARNING: Patram 1.5 MUST perform all document reading in the submitted product
and final benchmark evaluations. This adapter exists strictly for local dev
until BharatGen Patram API access is provisioned.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import litellm

from backend.app.core.logging import get_logger
from backend.app.core.reader.base import (
    DocumentReader,
    ImageInput,
    ParseFormat,
    ProviderName,
    ReaderResult,
    encode_image_to_data_url,
)
from backend.app.core.resilience import retry_async

logger = get_logger(__name__)

_PARSE_PROMPTS: dict[ParseFormat, str] = {
    "markdown": (
        "Transcribe this document page faithfully into clean Markdown. "
        "Preserve reading order, headings, lists, and render tables using Markdown pipe syntax. "
        "Describe charts concisely with exact visible labels and values. "
        "Return only the transcribed Markdown with no extra commentary."
    ),
    "html": (
        "Transcribe this document page faithfully into clean semantic HTML. "
        "Preserve reading order, headings, paragraphs, and render tables using "
        "<table>, <thead>, <tbody>, <tr>, <th>, and <td> tags. "
        "Return only the HTML fragment with no surrounding markdown fences or commentary."
    ),
    "json": (
        "Extract the structured content of this document page into valid JSON. "
        "Include a top-level object with keys: 'title' (string or null), "
        "'blocks' (list of objects with 'type' in ['heading','paragraph','table','chart','list'] "
        "and structured 'content'). For tables include 'headers' and 'rows'. "
        "Return only valid JSON with no surrounding markdown fences or commentary."
    ),
}

_ASK_SYSTEM_PROMPT = (
    "Answer the user's question using ONLY what is visible on this document page. "
    'If the answer is not present on the page, reply exactly with "not found". '
    "Do not extrapolate or guess."
)


def _extract_usage(response: Any) -> tuple[int | None, int | None, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return None, None, None

    def _get(key: str) -> int | None:
        val = getattr(usage, key, None)
        if val is None and isinstance(usage, dict):
            val = usage.get(key)
        return int(val) if isinstance(val, (int, float)) else None

    return _get("prompt_tokens"), _get("completion_tokens"), _get("total_tokens")


def _extract_choice(response: Any) -> tuple[str, bool]:
    choices = getattr(response, "choices", None)
    if choices is None and isinstance(response, dict):
        choices = response.get("choices")
    if not choices:
        return "", False

    first = choices[0]
    message = getattr(first, "message", None)
    if message is None and isinstance(first, dict):
        message = first.get("message")

    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")

    if isinstance(content, list):
        text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    else:
        text = str(content or "")

    finish_reason = getattr(first, "finish_reason", None)
    if finish_reason is None and isinstance(first, dict):
        finish_reason = first.get("finish_reason")

    truncated = str(finish_reason).lower() == "length"
    return text, truncated


class GeminiReader(DocumentReader):
    """DEV-ONLY vision document reader backed by LiteLLM (`VISION_LLM`)."""

    provider: ProviderName = "gemini"

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        max_concurrency: int = 4,
    ) -> None:
        if not model:
            raise ValueError("VISION_LLM must be set when READER=gemini.")
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive.")

        self.model = model
        self._api_key = api_key or None
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._semaphore = asyncio.Semaphore(max_concurrency)

        logger.warning(
            "dev_only_reader_initialized",
            provider=self.provider,
            model=self.model,
            message=(
                "Using DEV-ONLY Gemini reader via LiteLLM. "
                "Do NOT use for final hackathon submission or official evaluations."
            ),
        )

    async def _call_vision(
        self,
        *,
        image: ImageInput,
        prompt: str,
        system_prompt: str | None = None,
        format: ParseFormat | None = None,
        operation: str,
    ) -> ReaderResult:
        logger.warning(
            "dev_only_reader_call",
            provider=self.provider,
            model=self.model,
            operation=operation,
            format=format,
        )

        data_url = await asyncio.to_thread(encode_image_to_data_url, image)

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        )

        call_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "timeout": self.timeout_seconds,
            "drop_params": True,
        }
        if self._api_key:
            call_kwargs["api_key"] = self._api_key

        async def _invoke() -> Any:
            return await asyncio.wait_for(
                litellm.acompletion(**call_kwargs),
                timeout=self.timeout_seconds,
            )

        started = time.perf_counter()
        async with self._semaphore:
            response = await retry_async(
                _invoke,
                max_retries=self.max_retries,
                operation_name=f"gemini_reader.{operation}",
            )
        latency_ms = (time.perf_counter() - started) * 1000.0

        text, truncated = _extract_choice(response)
        input_tokens, output_tokens, total_tokens = _extract_usage(response)

        return ReaderResult(
            text=text,
            provider=self.provider,
            model=self.model,
            latency_ms=round(latency_ms, 2),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            truncated=truncated,
            format=format,
        )

    async def parse_page(
        self,
        image: ImageInput,
        format: ParseFormat = "markdown",
    ) -> ReaderResult:
        if format not in _PARSE_PROMPTS:
            raise ValueError(f"Unsupported parse format: {format!r}")
        return await self._call_vision(
            image=image,
            prompt=_PARSE_PROMPTS[format],
            format=format,
            operation="parse_page",
        )

    async def parse_region(
        self,
        image: ImageInput,
        instruction: str,
    ) -> ReaderResult:
        prompt = (
            "Follow this instruction strictly for the provided document region image:\n"
            f"{instruction}\n"
            "Return only the requested extracted content."
        )
        return await self._call_vision(
            image=image,
            prompt=prompt,
            format=None,
            operation="parse_region",
        )

    async def ask_page(
        self,
        image: ImageInput,
        question: str,
    ) -> ReaderResult:
        return await self._call_vision(
            image=image,
            prompt=question,
            system_prompt=_ASK_SYSTEM_PROMPT,
            format=None,
            operation="ask_page",
        )
