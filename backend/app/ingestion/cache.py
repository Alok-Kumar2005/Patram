"""Two-tier (disk + Neon Postgres) parse cache keyed by render & reader metadata."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from backend.app.core.logging import get_logger
from backend.app.db.repository import StoreRepository

logger = get_logger(__name__)


@dataclass(frozen=True)
class CachedParse:
    """Normalized cached parse result."""

    cache_key: str
    text: str
    provider: str
    model: str
    format: str
    latency_ms: float | None = None
    source: str = "disk"


def build_parse_cache_key(
    *,
    file_sha256: str,
    page_number: int,
    format: str,
    provider: str,
    model: str,
    prompt_version: str,
    dpi: int,
) -> str:
    """Build cache key from (file_sha256, page, format, provider, model, prompt_version, dpi)."""
    raw = "|".join(
        [
            file_sha256.lower(),
            str(page_number),
            format.lower(),
            provider.lower(),
            model,
            prompt_version,
            str(dpi),
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ParseCache:
    """Caches parsed page text on disk and in Neon Postgres."""

    def __init__(
        self,
        cache_dir: str | Path,
        repository: StoreRepository | None = None,
    ) -> None:
        self._cache_dir = Path(cache_dir)
        self._repository = repository

    def _entry_path(self, cache_key: str) -> Path:
        return self._cache_dir / f"{cache_key}.json"

    def _read_disk_sync(self, cache_key: str) -> CachedParse | None:
        path = self._entry_path(cache_key)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return CachedParse(
                cache_key=cache_key,
                text=str(payload["parsed_text"]),
                provider=str(payload["provider"]),
                model=str(payload["model"]),
                format=str(payload["format"]),
                latency_ms=payload.get("latency_ms"),
                source="disk",
            )
        except Exception as exc:
            logger.warning("parse_cache_disk_read_failed", key=cache_key, error=str(exc))
            return None

    def _write_disk_sync(self, cache_key: str, payload: dict[str, object]) -> None:
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._entry_path(cache_key)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(path)

    async def get(
        self,
        *,
        file_sha256: str,
        page_number: int,
        format: str,
        provider: str,
        model: str,
        prompt_version: str,
        dpi: int,
    ) -> CachedParse | None:
        cache_key = build_parse_cache_key(
            file_sha256=file_sha256,
            page_number=page_number,
            format=format,
            provider=provider,
            model=model,
            prompt_version=prompt_version,
            dpi=dpi,
        )

        hit = await asyncio.to_thread(self._read_disk_sync, cache_key)
        if hit is not None:
            return hit

        if self._repository is None:
            return None

        entry = await self._repository.get_parse_cache(cache_key)
        if entry is None:
            return None

        # Hydrate local disk cache from Neon
        await asyncio.to_thread(
            self._write_disk_sync,
            cache_key,
            {
                "cache_key": entry.cache_key,
                "file_sha256": entry.file_sha256,
                "page_number": entry.page_number,
                "format": entry.format,
                "provider": entry.provider,
                "model": entry.model,
                "prompt_version": entry.prompt_version,
                "dpi": entry.dpi,
                "parsed_text": entry.parsed_text,
                "latency_ms": entry.latency_ms,
            },
        )
        return CachedParse(
            cache_key=entry.cache_key,
            text=entry.parsed_text,
            provider=entry.provider,
            model=entry.model,
            format=entry.format,
            latency_ms=entry.latency_ms,
            source="neon",
        )

    async def put(
        self,
        *,
        file_sha256: str,
        page_number: int,
        format: str,
        provider: str,
        model: str,
        prompt_version: str,
        dpi: int,
        parsed_text: str,
        latency_ms: float | None = None,
    ) -> str:
        cache_key = build_parse_cache_key(
            file_sha256=file_sha256,
            page_number=page_number,
            format=format,
            provider=provider,
            model=model,
            prompt_version=prompt_version,
            dpi=dpi,
        )
        payload: dict[str, object] = {
            "cache_key": cache_key,
            "file_sha256": file_sha256,
            "page_number": page_number,
            "format": format,
            "provider": provider,
            "model": model,
            "prompt_version": prompt_version,
            "dpi": dpi,
            "parsed_text": parsed_text,
            "latency_ms": latency_ms,
        }
        await asyncio.to_thread(self._write_disk_sync, cache_key, payload)

        if self._repository is not None:
            await self._repository.put_parse_cache(
                cache_key=cache_key,
                file_sha256=file_sha256,
                page_number=page_number,
                format=format,
                provider=provider,
                model=model,
                prompt_version=prompt_version,
                dpi=dpi,
                parsed_text=parsed_text,
                latency_ms=latency_ms,
            )
        return cache_key
