"""Async PostgreSQL checkpoint store for agent memory."""

from __future__ import annotations

import asyncio
from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from backend.app.core.settings import Settings, get_settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


async def create_checkpoint_pool(settings: Settings | None = None) -> AsyncConnectionPool:
    """Create async psycopg connection pool for checkpoints.
    
    Neon closes idle connections, so we configure autocommit and handle reconnections.
    
    Returns:
        AsyncConnectionPool: Configured pool for AsyncPostgresSaver.
    """
    cfg = settings or get_settings()
    
    if not cfg.database_url:
        raise ValueError("DATABASE_URL environment variable is required")
    
    logger.info("creating_checkpoint_pool")
    
    # Create pool with Neon-compatible settings
    pool = AsyncConnectionPool(
        conninfo=cfg.database_url,
        min_size=1,
        max_size=10,
        timeout=30.0,
        # Neon-compatible settings
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
            "prepare_threshold": 0,  # Disable prepared statements for Neon
        },
    )
    
    # Wait for pool to be ready
    await pool.wait()
    
    logger.info("checkpoint_pool_ready")
    
    return pool


async def create_checkpointer(
    pool: AsyncConnectionPool | None = None,
    settings: Settings | None = None,
) -> AsyncPostgresSaver:
    """Create AsyncPostgresSaver for LangGraph checkpointing.
    
    Args:
        pool: Optional existing connection pool. If None, creates a new one.
        settings: Optional settings override.
        
    Returns:
        AsyncPostgresSaver: Configured checkpointer.
    """
    cfg = settings or get_settings()
    
    if pool is None:
        pool = await create_checkpoint_pool(cfg)
    
    # Create saver
    saver = AsyncPostgresSaver(pool)
    
    # Run setup to create checkpoint tables if they don't exist
    await saver.setup()
    
    logger.info("checkpointer_ready")
    
    return saver


async def close_checkpoint_pool(pool: AsyncConnectionPool) -> None:
    """Close checkpoint connection pool gracefully."""
    logger.info("closing_checkpoint_pool")
    await pool.close()
    logger.info("checkpoint_pool_closed")
