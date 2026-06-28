"""Data-access layer over the relational graph.

Entity + hypothesis *resolution* (dedup) uses name/alias match then pgvector
cosine similarity, with thresholds from the params registry. Opinion recompute
loads only LIVE evidence (valid_to IS NULL), converts to engine Atoms, and writes
the derived caches back onto the hypothesis (caches are derived, never truth).
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from service.belief import Atom, compute_opinion, opinion_to_labels
from service.db.models import (
    Entity,
    Evidence,
    Event,
    Hypothesis,
    Representation,
)
from service.embeddings import embed
from service.params.resolver import Params


# --- Entities ---------------------------------------------------------------
async def get_or_create_self(session: AsyncSession, name: str) -> Entity:
    row = (await session.execute(
        select(Entity).where(Entity.type == "self").limit(1)
    )).scalar_one_or_none()
    if row:
        return row
    ent = Entity(type="self", canonical_name=name, embedding=embed(name))
    session.add(ent)
    await session.flush()
    return ent


async def resolve_entity(
    session: AsyncSession, name: str, etype: str, params: Params
) -> Entity:
    name = name.strip()
    # 1) exact (case-insensitive) canonical name
    row = (await session.execute(
        select(Entity).where(func.lower(Entity.canonical_name) == name.lower())
    )).scalars().first()
    if row:
        return row
    # 2) alias contains
    row = (await session.execute(
        select(Entity).where(Entity.aliases.contains([name]))
    )).scalars().first()
    if row:
        return row
    # 3) vector nearest neighbour within threshold
    vec = embed(name)
    sim_thresh = params.f("entity_merge_similarity")
    max_dist = 1.0 - sim_thresh
    nearest = (await session.execute(
        select(Entity, Entity.embedding.cosine_distance(vec).label("dist"))
        .where(Entity.embedding.isnot(None))
        .order_by("dist")
        .limit(1)
    )).first()
    if nearest and nearest.dist is not None and nearest.dist <= max_dist:
        return nearest[0]
    # 4) create
    ent = Entity(type=etype, canonical_name=name, aliases=[], embedding=vec)
    session.add(ent)
    await session.flush()
    return ent


async def get_or_create_representation(
    session: AsyncSession, observer_id: uuid.UUID, observed_id: uuid.UUID
) -> Representation:
    row = (await session.execute(
        select(Representation).where(
            Representation.observer_entity_id == observer_id,
            Representation.observed_entity_id == observed_id,
        )
    )).scalar_one_or_none()
    if row:
        return row
    rep = Representation(observer_entity_id=observer_id, observed_entity_id=observed_id)
    session.add(rep)
    await session.flush()
    return rep


# --- Hypotheses -------------------------------------------------------------
async def resolve_hypothesis(
    session: AsyncSession,
    representation_id: uuid.UUID,
    level: str,
    statement: str,
    params: Params,
) -> Hypothesis:
    statement = statement.strip()
    # exact statement within the same representation+level
    row = (await session.execute(
        select(Hypothesis).where(
            Hypothesis.representation_id == representation_id,
            Hypothesis.level == level,
            func.lower(Hypothesis.statement) == statement.lower(),
        )
    )).scalars().first()
    if row:
        return row
    # vector nearest within representation+level
    vec = embed(statement)
    max_dist = 1.0 - params.f("hypothesis_dedup_threshold")
    nearest = (await session.execute(
        select(Hypothesis, Hypothesis.embedding.cosine_distance(vec).label("dist"))
        .where(
            Hypothesis.representation_id == representation_id,
            Hypothesis.level == level,
            Hypothesis.embedding.isnot(None),
        )
        .order_by("dist")
        .limit(1)
    )).first()
    if nearest and nearest.dist is not None and nearest.dist <= max_dist:
        return nearest[0]
    hyp = Hypothesis(representation_id=representation_id, level=level,
                     statement=statement, embedding=vec)
    session.add(hyp)
    await session.flush()
    return hyp


# --- Events + evidence ------------------------------------------------------
async def add_event(
    session: AsyncSession, *, source: str, content: str, speaker: str,
    occurred_at: datetime, source_ref: str = "", etype: str = "message",
    actor_entity_id: Optional[uuid.UUID] = None, raw: Optional[dict] = None,
) -> Event:
    ev = Event(source=source, content=content, source_ref=source_ref, type=etype,
               actor_entity_id=actor_entity_id, raw=raw or {},
               embedding=embed(content[:1000]), occurred_at=occurred_at)
    session.add(ev)
    await session.flush()
    return ev


async def add_evidence(
    session: AsyncSession, *, hypothesis_id: uuid.UUID, event_id: uuid.UUID,
    relation: str, strength: str, excerpt: str, rationale: str, source: str,
    occurred_at: datetime, contexts: Optional[list[str]] = None,
    target_atom_id: Optional[uuid.UUID] = None,
) -> Evidence:
    atom = Evidence(
        hypothesis_id=hypothesis_id, event_id=event_id, relation=relation,
        strength=strength, excerpt=excerpt, rationale=rationale, source=source,
        contexts=contexts or [], occurred_at=occurred_at, target_atom_id=target_atom_id,
    )
    session.add(atom)
    await session.flush()
    return atom


# --- Opinion recompute ------------------------------------------------------
def _evidence_to_atom(e: Evidence) -> Atom:
    return Atom(
        id=str(e.id), relation=e.relation, strength=e.strength,
        source_id=e.source or str(e.event_id), event_id=str(e.event_id),
        occurred_at=e.occurred_at,
        target_atom_id=str(e.target_atom_id) if e.target_atom_id else None,
        valid=True,
    )


async def live_atoms(session: AsyncSession, hypothesis_id: uuid.UUID) -> list[Atom]:
    rows = (await session.execute(
        select(Evidence).where(
            Evidence.hypothesis_id == hypothesis_id,
            Evidence.valid_to.is_(None),
        )
    )).scalars().all()
    return [_evidence_to_atom(e) for e in rows]


async def recompute_hypothesis(
    session: AsyncSession, hyp: Hypothesis, params: Params,
    *, now: Optional[datetime] = None,
) -> Hypothesis:
    atoms = await live_atoms(session, hyp.id)
    op = compute_opinion(atoms, params, level=hyp.level, now=now)
    lab = opinion_to_labels(op, params, level=hyp.level)
    hyp.opinion_cache = {
        "b": round(op.belief, 4), "d": round(op.disbelief, 4), "u": round(op.uncertainty, 4),
        "r": round(op.r, 4), "s": round(op.s, 4),
        "n_support": op.n_support, "n_oppose": op.n_oppose,
        "n_sources": op.n_sources, "distinct_contexts": op.distinct_contexts,
        "expected": round(lab.expected, 4),
    }
    hyp.lean_cache = lab.lean
    hyp.volume_cache = lab.volume
    hyp.status_cache = lab.status
    hyp.computed_at = now or datetime.now(timezone.utc)
    await session.flush()
    return hyp


# --- Recall helpers ---------------------------------------------------------
async def hypotheses_for_observed(
    session: AsyncSession, observer_id: uuid.UUID, observed_id: uuid.UUID
) -> list[Hypothesis]:
    return list((await session.execute(
        select(Hypothesis)
        .join(Representation, Hypothesis.representation_id == Representation.id)
        .where(
            Representation.observer_entity_id == observer_id,
            Representation.observed_entity_id == observed_id,
        )
    )).scalars().all())


async def entity_by_name(session: AsyncSession, name: str) -> Optional[Entity]:
    return (await session.execute(
        select(Entity).where(func.lower(Entity.canonical_name) == name.strip().lower())
    )).scalars().first()
