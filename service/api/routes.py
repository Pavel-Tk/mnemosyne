"""All HTTP routes in one module (small surface; kept together for clarity)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import APIRouter, Body, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from service.api.deps import get_llm, get_observer_id, get_session
from service.db import repository as repo
from service.db.models import Entity, Evidence, Hypothesis, Representation
from service.evaluator import evaluate
from service.ingest.envelope import Event, normalize_hermes_turn
from service.ingest.pipeline import ingest_event
from service.llm import LLM
from service.params import PARAMS
from service.params import store as pstore
from service.recall import build_cards, build_diff, format_cards, format_diff

router = APIRouter()


# --- ingest -----------------------------------------------------------------
class TurnIn(BaseModel):
    user_content: str = ""
    assistant_content: str = ""
    session_id: str = ""
    messages: Optional[list[dict[str, Any]]] = None


@router.post("/events")
async def post_events(turn: TurnIn, session: AsyncSession = Depends(get_session),
                      llm: LLM = Depends(get_llm)):
    from service.config import get_settings
    params = await pstore.resolved_params(session)
    observer_id = await get_observer_id(session)
    events = normalize_hermes_turn(
        turn.user_content, turn.assistant_content, session_id=turn.session_id,
        messages=turn.messages, self_name=get_settings().self_name,
    )
    all_changes = []
    n_obs = 0
    for ev in events:
        res = await ingest_event(session, llm, params, ev, observer_id=observer_id)
        all_changes.extend(res.changes)
        n_obs += res.n_observations
    diff = build_diff(all_changes, params)
    return {"n_events": len(events), "n_observations": n_obs,
            "diff": diff, "diff_text": format_diff(diff)}


# --- recall (cards; prefetch) -----------------------------------------------
@router.post("/recall")
async def post_recall(session: AsyncSession = Depends(get_session)):
    params = await pstore.resolved_params(session)
    observer_id = await get_observer_id(session)
    cards = await build_cards(session, observer_id, params)
    return {"cards": cards, "cards_text": format_cards(cards, params)}


# --- query (dialectic; evaluator) -------------------------------------------
class QueryIn(BaseModel):
    observed: str
    query: str


@router.post("/query")
async def post_query(q: QueryIn, session: AsyncSession = Depends(get_session),
                     llm: LLM = Depends(get_llm)):
    params = await pstore.resolved_params(session)
    observer_id = await get_observer_id(session)
    return await evaluate(session, llm, params, observer_id=observer_id,
                          observed_name=q.observed, query=q.query)


# --- inspect ----------------------------------------------------------------
@router.get("/entities")
async def get_entities(session: AsyncSession = Depends(get_session)):
    rows = (await session.execute(select(Entity))).scalars().all()
    return [{"id": str(e.id), "type": e.type, "name": e.canonical_name,
             "aliases": e.aliases} for e in rows]


@router.get("/hypotheses/{hypothesis_id}")
async def get_hypothesis(hypothesis_id: str, session: AsyncSession = Depends(get_session)):
    hyp = (await session.execute(
        select(Hypothesis).where(Hypothesis.id == uuid.UUID(hypothesis_id))
    )).scalar_one_or_none()
    if hyp is None:
        raise HTTPException(404, "no such hypothesis")
    atoms = (await session.execute(
        select(Evidence).where(Evidence.hypothesis_id == hyp.id)
    )).scalars().all()
    return {
        "id": str(hyp.id), "statement": hyp.statement, "level": hyp.level,
        "lean": hyp.lean_cache, "volume": hyp.volume_cache, "status": hyp.status_cache,
        "opinion": hyp.opinion_cache,
        "evidence": [{"id": str(a.id), "relation": a.relation, "strength": a.strength,
                      "excerpt": a.excerpt, "rationale": a.rationale, "source": a.source,
                      "live": a.valid_to is None,
                      "occurred_at": a.occurred_at.isoformat()} for a in atoms],
    }


# --- dream ------------------------------------------------------------------
@router.post("/dream")
async def post_dream(session: AsyncSession = Depends(get_session), llm: LLM = Depends(get_llm)):
    from service.dream.runner import run_dream
    params = await pstore.resolved_params(session)
    return await run_dream(session, llm, params)


# --- params -----------------------------------------------------------------
@router.get("/params")
async def get_params(entity_type: Optional[str] = None, person_id: Optional[str] = None,
                     session: AsyncSession = Depends(get_session)):
    resolved = await pstore.resolved_params(session, entity_type=entity_type, person_id=person_id)
    return {
        "params": [
            {"name": s.name, "stage": s.stage, "type": s.type, "default": s.default,
             "min": s.min, "max": s.max, "choices": s.choices, "tunable": s.tunable,
             "guardrail_protected": s.guardrail_protected, "description": s.description,
             "value": resolved.get(s.name)}
            for s in PARAMS.values()
        ]
    }


class ParamPatch(BaseModel):
    scope_type: str = "global"          # global | entity_type | person
    scope_id: str = ""
    values: dict[str, Any]
    reason: str = ""
    source: str = "manual"              # manual | eval_layer


@router.patch("/params")
async def patch_params(patch: ParamPatch, session: AsyncSession = Depends(get_session)):
    try:
        return await pstore.set_params(
            session, scope_type=patch.scope_type, scope_id=patch.scope_id,
            values=patch.values, reason=patch.reason, source=patch.source)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.get("/params/versions")
async def get_versions(session: AsyncSession = Depends(get_session)):
    return await pstore.list_versions(session)


@router.post("/params/rollback/{version_id}")
async def post_rollback(version_id: str, session: AsyncSession = Depends(get_session)):
    try:
        return await pstore.rollback(session, version_id)
    except ValueError as e:
        raise HTTPException(404, str(e))


# --- metrics (guardrail signals the external optimizer reads) ----------------
@router.get("/metrics")
async def get_metrics(session: AsyncSession = Depends(get_session)):
    from service.eval.consistency_harness import current_metrics
    return await current_metrics(session)
