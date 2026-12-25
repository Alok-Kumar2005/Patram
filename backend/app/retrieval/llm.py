"""Async LLM client routed exclusively through LiteLLM with fallback models."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any, Protocol

import litellm

from backend.app.core.logging import get_logger
from backend.app.core.resilience import retry_async
from backend.app.core.settings import Settings, get_settings

logger = get_logger(__name__)


class LLMClient(Protocol):
    """Minimal async chat-completion protocol used by retrieval and tests."""

    async def acomplete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str: ...


def _resolve_api_key(model: str, settings: Settings | None) -> str | None:
    if settings is None:
        return None
    if model.startswith("groq/") and settings.groq_api_key:
        return settings.groq_api_key
    if model.startswith("gemini/") and settings.gemini_api_key:
        return settings.gemini_api_key
    return None


def _extract_content(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if choices is None and isinstance(response, dict):
        choices = response.get("choices")
    if not choices:
        raise ValueError("LLM response did not contain any choices.")
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else getattr(first, "message", None)
    if message is None:
        raise ValueError("LLM response choice did not contain a message.")
    content = (
        message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
    )
    if content is None:
        return ""
    return str(content)


class LiteLLMClient:
    """Async completion client using ``PRIMARY_LLM`` and ``FALLBACK_LLMS`` via LiteLLM."""

    def __init__(
        self,
        *,
        primary_model: str,
        fallback_models: Sequence[str] = (),
        timeout_seconds: float = 45.0,
        max_retries: int = 3,
        settings: Settings | None = None,
    ) -> None:
        if not primary_model:
            raise ValueError("PRIMARY_LLM must be set.")
        self.models: list[str] = [primary_model, *[m for m in fallback_models if m]]
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._settings = settings

    async def acomplete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:
        """Call ``litellm.acompletion``, trying fallback models if the primary fails."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        last_error: Exception | None = None

        for model in self.models:
            call_kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "timeout": self.timeout_seconds,
            }
            api_key = _resolve_api_key(model, self._settings)
            if api_key:
                call_kwargs["api_key"] = api_key

            async def _invoke(kwargs: dict[str, Any] = call_kwargs) -> Any:
                return await asyncio.wait_for(
                    litellm.acompletion(**kwargs),
                    timeout=self.timeout_seconds,
                )

            try:
                response = await retry_async(
                    _invoke,
                    max_retries=self.max_retries,
                    operation_name=f"litellm_complete:{model}",
                )
                return _extract_content(response)
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "llm_model_failed_trying_fallback",
                    model=model,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )

        assert last_error is not None
        raise last_error


def get_llm_client(settings: Settings | None = None) -> LiteLLMClient:
    """Create a configured ``LiteLLMClient`` from application settings."""
    cfg = settings or get_settings()
    return LiteLLMClient(
        primary_model=cfg.primary_llm,
        fallback_models=cfg.fallback_llms,
        timeout_seconds=cfg.llm_timeout_seconds,
        max_retries=cfg.llm_max_retries,
        settings=cfg,
    )

