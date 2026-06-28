"""The evaluator gathers the relevant evidence subgraph for an entity, renders the
engine's beliefs+labels into a context block, and asks the LLM to answer the query
faithfully to those labels. The LLM explains; it never re-scores.
"""

from __future__ import annotations

import uuid
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from service.db import repository as repo
from service.db.models import Evidence
from service.llm import LLM
from service.llm.prompts import evaluator_messages
from service.params.resolver import Params


async def _beliefs_block(
    session: AsyncSession, observer_id: uuid.UUID, observed_id: uuid.UUID, params: Params
) -> tuple[str, list[dict]]:
    hyps = await repo.hypotheses_for_observed(session, observer_id, observed_id)
    # rank by belief expectation; keep the most-evidenced first
    hyps.sort(key=lambda h: h.opinion_cache.get("expected", 0.0), reverse=True)

    lines: list[str] = []
    used: list[dict] = []
    k = params.i("vector_top_k")
    for h in hyps:
        atoms = (await session.execute(
            select(Evidence).where(
                Evidence.hypothesis_id == h.id, Evidence.valid_to.is_(None)
            ).limit(6)
        )).scalars().all()
        vol = "" if h.volume_cache == "solid" else f", {h.volume_cache}"
        lines.append(f"- {h.statement}  [{h.lean_cache}{vol}; {h.status_cache}]")
        for a in atoms:
            lines.append(f"    ({a.relation}/{a.strength}) “{a.excerpt}”")
        used.append({"statement": h.statement, "lean": h.lean_cache,
                     "volume": h.volume_cache, "status": h.status_cache})
        if len(used) >= k:
            break
    return ("\n".join(lines) if lines else "(nothing known yet)"), used


async def evaluate(
    session: AsyncSession, llm: LLM, params: Params,
    *, observer_id: uuid.UUID, observed_name: str, query: str,
) -> dict:
    observed = await repo.entity_by_name(session, observed_name)
    if observed is None:
        return {"answer": f"I have no representation of '{observed_name}' yet.",
                "beliefs": [], "found": False}

    block, used = await _beliefs_block(session, observer_id, observed.id, params)
    msgs = evaluator_messages(observed_name, query, block)
    answer = await llm.complete(
        msgs, model=params.get("evaluator_model"),
        temperature=params.f("evaluator_temperature"), max_tokens=800,
    )
    return {"answer": answer.strip(), "beliefs": used, "found": True}
