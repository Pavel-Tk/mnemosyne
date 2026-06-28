"""DB-backed parameter overrides with hierarchical resolution + versioning.

Resolution order (later wins): global -> entity_type -> person. Writes are clamped
to each ParamSpec's domain (guardrail), versioned with provenance, and rollback-able.
Registry defaults live in code (spec.py); only overrides live in the DB.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from service.db.models import ParameterOverride, ParameterVersion
from service.params.resolver import Params
from service.params.spec import PARAMS


def _scope(scope_type: str, scope_id: str = "") -> tuple[str, str]:
    if scope_type == "global":
        return "global", ""
    if scope_type not in {"entity_type", "person"}:
        raise ValueError(f"bad scope_type {scope_type!r}")
    if not scope_id:
        raise ValueError(f"scope_type {scope_type} requires scope_id")
    return scope_type, scope_id


async def _overrides_for(session: AsyncSession, scope_type: str, scope_id: str) -> dict[str, Any]:
    rows = (await session.execute(
        select(ParameterOverride).where(
            ParameterOverride.scope_type == scope_type,
            ParameterOverride.scope_id == scope_id,
        )
    )).scalars().all()
    return {r.name: r.value.get("v") for r in rows}


async def resolved_params(
    session: AsyncSession, *, entity_type: Optional[str] = None,
    person_id: Optional[str] = None,
) -> Params:
    merged: dict[str, Any] = {}
    merged.update(await _overrides_for(session, "global", ""))
    if entity_type:
        merged.update(await _overrides_for(session, "entity_type", entity_type))
    if person_id:
        merged.update(await _overrides_for(session, "person", person_id))
    return Params(merged)


async def set_params(
    session: AsyncSession, *, scope_type: str, scope_id: str, values: dict[str, Any],
    reason: str = "", source: str = "manual",
) -> dict:
    st, sid = _scope(scope_type, scope_id)
    diff: dict[str, dict] = {}
    version = ParameterVersion(scope_type=st, scope_id=sid, reason=reason, source=source, diff={})
    session.add(version)
    await session.flush()

    for name, value in values.items():
        if name not in PARAMS:
            raise ValueError(f"unknown parameter {name!r}")
        spec = PARAMS[name]
        if not spec.tunable:
            raise ValueError(f"parameter {name!r} is not tunable")
        clamped = spec.clamp(value)  # guardrail: domain enforcement
        existing = (await session.execute(
            select(ParameterOverride).where(
                ParameterOverride.scope_type == st,
                ParameterOverride.scope_id == sid,
                ParameterOverride.name == name,
            )
        )).scalar_one_or_none()
        old = existing.value.get("v") if existing else spec.default
        diff[name] = {"old": old, "new": clamped}
        if existing:
            existing.value = {"v": clamped}
            existing.version_id = version.id
        else:
            session.add(ParameterOverride(scope_type=st, scope_id=sid, name=name,
                                          value={"v": clamped}, version_id=version.id))

    version.diff = diff
    await session.commit()
    return {"version_id": str(version.id), "diff": diff}


async def list_versions(session: AsyncSession, limit: int = 50) -> list[dict]:
    rows = (await session.execute(
        select(ParameterVersion).order_by(ParameterVersion.ts.desc()).limit(limit)
    )).scalars().all()
    return [{"id": str(v.id), "ts": v.ts.isoformat(), "scope_type": v.scope_type,
             "scope_id": v.scope_id, "reason": v.reason, "source": v.source,
             "diff": v.diff} for v in rows]


async def rollback(session: AsyncSession, version_id: str) -> dict:
    v = (await session.execute(
        select(ParameterVersion).where(ParameterVersion.id == uuid.UUID(version_id))
    )).scalar_one_or_none()
    if v is None:
        raise ValueError(f"unknown version {version_id}")
    revert = {name: d["old"] for name, d in (v.diff or {}).items()}
    return await set_params(session, scope_type=v.scope_type, scope_id=v.scope_id,
                            values=revert, reason=f"rollback of {version_id}",
                            source="manual")
