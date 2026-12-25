"""Async Neon Postgres connection pool management via psycopg_pool."""

from __future__ import annotations

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from backend.app.core.logging import get_logger
from backend.app.core.settings import Settings, get_settings

logger = get_logger(__name__)

_pool: AsyncConnectionPool | None = None
_checkpointer: AsyncPostgresSaver | None = None


async def init_pool(
    database_url: str | None = None,
    *,
    min_size: int = 1,
    max_size: int = 10,
    settings: Settings | None = None,
) -> AsyncConnectionPool:
    """Create and open the global async psycopg connection pool."""
    global _pool
    if _pool is not None and not _pool.closed:
        return _pool

    cfg = settings or get_settings()
    dsn = database_url or cfg.database_url
    if not dsn:
        raise ValueError("DATABASE_URL must be configured to connect to Neon Postgres.")

    pool = AsyncConnectionPool(
        conninfo=dsn,
        min_size=min_size,
        max_size=max_size,
        kwargs={"row_factory": dict_row, "autocommit": False},
        open=False,
    )
    await pool.open(wait=True)
    _pool = pool
    logger.info("postgres_pool_opened", min_size=min_size, max_size=max_size)
    return pool


def get_pool() -> AsyncConnectionPool:
    """Return the active global connection pool."""
    if _pool is None or _pool.closed:
        raise RuntimeError("Postgres connection pool has not been initialized.")
    return _pool


async def close_pool() -> None:
    """Close the global connection pool if open."""
    global _pool, _checkpointer
    if _checkpointer is not None:
        # AsyncPostgresSaver doesn't require explicit close
        _checkpointer = None
    if _pool is not None and not _pool.closed:
        await _pool.close()
        logger.info("postgres_pool_closed")
    _pool = None



async def get_checkpoint_saver() -> AsyncPostgresSaver | None:
    """Return or create the global AsyncPostgresSaver for LangGraph checkpointing."""
    global _checkpointer
    if _checkpointer is not None:
        return _checkpointer

    if _pool is None or _pool.closed:
        return None

    cfg = get_settings()
    if not cfg.database_url:
        return None

    _checkpointer = AsyncPostgresSaver.from_conn_string(cfg.database_url)
    await _checkpointer.setup()
    logger.info("checkpoint_saver_initialized")
    return _checkpointer
