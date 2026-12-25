"""Shared FastAPI dependencies for auth and runtime services."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import Depends, Header, HTTPException, Request, status

from backend.app.db.repository import StoreRepository
from backend.app.ingestion.manager import IngestionManager


async def get_current_user_id(
    x_user_id: Annotated[str | None, Header(alias="X-User-Id")] = None,
) -> UUID:
    """Resolve authenticated user UUID from request header.

    Enforces auth presence on user-facing routes so no unauthenticated request
    can access chats or documents. Replace with verified JWT claims in auth milestone.
    """
    if not x_user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-User-Id authentication header.",
        )
    try:
        return UUID(x_user_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid X-User-Id header; expected UUID.",
        ) from exc


def get_repository(request: Request) -> StoreRepository:
    repo = getattr(request.app.state, "repository", None)
    if repo is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database repository is not configured.",
        )
    return repo


def get_ingestion_manager(request: Request) -> IngestionManager:
    manager = getattr(request.app.state, "ingestion_manager", None)
    if manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ingestion service is not configured.",
        )
    return manager


CurrentUserId = Annotated[UUID, Depends(get_current_user_id)]
RepositoryDep = Annotated[StoreRepository, Depends(get_repository)]
IngestionManagerDep = Annotated[IngestionManager, Depends(get_ingestion_manager)]

