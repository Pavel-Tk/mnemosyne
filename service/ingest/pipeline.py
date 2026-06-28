"""Ingest pipeline: Event -> persisted events + evidence + recomputed beliefs.

Resolves each observation's entity and hypothesis (dedup against the graph),
inserts the evidence atom, and recomputes the affected hypothesis opinion. Returns
a change-set (new / shifted / now-contested beliefs) for proactive surfacing.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from service.db import repository as repo
from service.ingest.deriver import extract_observations
from service.ingest.envelope import Event
from service.llm import LLM
from service.params.resolver import Params


@dataclass
class BeliefChange:
    hypothesis_id: str
    observed: str
    level: str
    statement: str
    created: bool
    before: Optional[dict]   # {lean, volume, status} or None if new
    after: dict              # {lean, volume, status, expected}


@dataclass
class IngestResult:
    event_ids: list[str] = field(default_factory=list)
    n_observations: int = 0
    changes: list[BeliefChange] = field(default_factory=list)


async def ingest_event(
    session: AsyncSession, llm: LLM, params: Params, event: Event,
    *, observer_id: uuid.UUID,
) -> IngestResult:
    result = IngestResult()

    ev_row = await repo.add_event(
        session, source=event.source, content=event.content, speaker=event.speaker,
        occurred_at=event.occurred_at, source_ref=event.source_ref, etype=event.type,
        raw=event.raw,
    )
    result.event_ids.append(str(ev_row.id))

    observations = await extract_observations(llm, event, params, event_id=str(ev_row.id))
    result.n_observations = len(observations)

    affected: dict[uuid.UUID, tuple] = {}  # hyp_id -> (hyp, before, created)
    for o in observations:
        observed = await repo.resolve_entity(session, o.observed, o.type, params)
        rep = await repo.get_or_create_representation(session, observer_id, observed.id)
        hyp = await repo.resolve_hypothesis(session, rep.id, o.level, o.hypothesis, params)

        if hyp.id not in affected:
            created = hyp.computed_at is None and not hyp.opinion_cache
            before = None if created else {
                "lean": hyp.lean_cache, "volume": hyp.volume_cache, "status": hyp.status_cache,
                "expected": hyp.opinion_cache.get("expected", 0.0),
            }
            affected[hyp.id] = (hyp, before, created, observed.canonical_name)

        await repo.add_evidence(
            session, hypothesis_id=hyp.id, event_id=ev_row.id, relation=o.relation,
            strength=o.strength, excerpt=o.excerpt, rationale=o.rationale,
            source=o.source_id, occurred_at=o.occurred_at, contexts=[],
        )

    for hyp_id, (hyp, before, created, observed_name) in affected.items():
        await repo.recompute_hypothesis(session, hyp, params)
        result.changes.append(BeliefChange(
            hypothesis_id=str(hyp_id), observed=observed_name, level=hyp.level,
            statement=hyp.statement, created=created, before=before,
            after={"lean": hyp.lean_cache, "volume": hyp.volume_cache,
                   "status": hyp.status_cache,
                   "expected": hyp.opinion_cache.get("expected", 0.0)},
        ))

    await session.commit()
    return result
