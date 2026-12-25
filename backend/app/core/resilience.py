"""Shared async rate limiting and retry helpers for external API clients."""

from __future__ import annotations

import asyncio
import random
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import TypeVar

from backend.app.core.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T")
_RETRY_AFTER_RE = re.compile(r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s)", re.IGNORECASE)


def _extract_retry_after_seconds(exc: BaseException) -> float | None:
    """Parse provider retry-after hints from exception text (e.g. Groq 429 messages)."""
    match = _RETRY_AFTER_RE.search(str(exc))
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2).lower()
    return value / 1000.0 if unit == "ms" else value


def is_rate_limit_error(exc: BaseException) -> bool:
    """Return True if an exception looks like an HTTP 429 / rate limit error."""
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    return (
        "ratelimit" in name
        or "rate_limit" in name
        or "toomanyrequests" in name
        or "429" in message
        or "rate limit" in message
        or "resource_exhausted" in message
        or "quota" in message
    )


def is_retryable_error(exc: BaseException) -> bool:
    """Return True if an exception is transient and safe to retry."""
    if is_rate_limit_error(exc):
        return True
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in {408, 429, 500, 502, 503, 504}:
        return True
    name = type(exc).__name__.lower()
    return any(
        token in name
        for token in (
            "timeout",
            "connection",
            "serviceunavailable",
            "internalserver",
            "apiconnection",
            "badgateway",
        )
    )


class AsyncRateLimiter:
    """Sliding-window async rate limiter for requests (and optional tokens) per minute."""

    def __init__(
        self,
        max_requests_per_minute: int,
        max_tokens_per_minute: int | None = None,
    ) -> None:
        if max_requests_per_minute <= 0:
            raise ValueError("max_requests_per_minute must be positive.")
        self.max_requests_per_minute = max_requests_per_minute
        self.max_tokens_per_minute = max_tokens_per_minute
        self._window_seconds = 60.0
        self._request_times: deque[float] = deque()
        self._token_entries: deque[tuple[float, int]] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self, estimated_tokens: int = 0) -> None:
        """Wait until one request (and estimated tokens) fit within the 60s window."""
        while True:
            sleep_for = 0.0
            async with self._lock:
                now = time.monotonic()
                cutoff = now - self._window_seconds

                while self._request_times and self._request_times[0] <= cutoff:
                    self._request_times.popleft()
                while self._token_entries and self._token_entries[0][0] <= cutoff:
                    self._token_entries.popleft()

                if len(self._request_times) >= self.max_requests_per_minute:
                    sleep_for = max(sleep_for, self._request_times[0] + self._window_seconds - now)

                if self.max_tokens_per_minute is not None and estimated_tokens > 0:
                    used_tokens = sum(t for _, t in self._token_entries)
                    if (
                        self._token_entries
                        and used_tokens + estimated_tokens > self.max_tokens_per_minute
                    ):
                        sleep_for = max(
                            sleep_for, self._token_entries[0][0] + self._window_seconds - now
                        )

                if sleep_for <= 0.0:
                    self._request_times.append(now)
                    if self.max_tokens_per_minute is not None and estimated_tokens > 0:
                        self._token_entries.append((now, estimated_tokens))
                    return

            await asyncio.sleep(min(sleep_for + 0.05, self._window_seconds))


async def retry_async(
    operation: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    operation_name: str = "api_call",
    should_retry: Callable[[BaseException], bool] = is_retryable_error,
) -> T:
    """Execute an async callable with exponential backoff and jitter on retryable errors."""
    attempt = 0
    while True:
        try:
            return await operation()
        except Exception as exc:
            if attempt >= max_retries or not should_retry(exc):
                raise
            delay = min(max_delay, base_delay * (2**attempt))
            hint = _extract_retry_after_seconds(exc)
            if hint is not None:
                delay = min(max_delay, max(delay, hint + 0.5))
            jitter = random.uniform(0.0, delay * 0.25)
            wait_seconds = delay + jitter
            logger.warning(
                "retrying_async_operation",
                operation=operation_name,
                attempt=attempt + 1,
                max_retries=max_retries,
                wait_seconds=round(wait_seconds, 2),
                error_type=type(exc).__name__,
                rate_limited=is_rate_limit_error(exc),
            )
            await asyncio.sleep(wait_seconds)
            attempt += 1

