"""Shared FastAPI dependencies: DB session, LLM client, the self/observer entity."""

from __future__ import annotations

import uuid
from typing import AsyncIterator

from sqlalchemy.ext.asyncio import AsyncSession

from service.config import get_settings
from service.db import repository as repo
from service.db.session import get_sessionmaker
from service.llm import LLM

_llm: LLM | None = None


async def get_session() -> AsyncIterator[AsyncSession]:
    async with get_sessionmaker()() as session:
        yield session


def get_llm() -> LLM:
    global _llm
    if _llm is None:
        s = get_settings()
        _llm = LLM(s.openrouter_api_key, s.openrouter_base_url)
    return _llm


async def get_observer_id(session: AsyncSession) -> uuid.UUID:
    """The default observer is 'you' (the self peer)."""
    self_ent = await repo.get_or_create_self(session, get_settings().self_name)
    await session.commit()
    return self_ent.id
