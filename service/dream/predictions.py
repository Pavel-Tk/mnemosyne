"""Violation-of-Expectation loop.

generate: high-lean beliefs spawn concrete, checkable predictions.
resolve : a confirming/violating observation becomes a STRONG evidence atom on the
          belief (supports / rebutting), so the model self-corrects against reality
          rather than against its own guesses.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from service.db import repository as repo
from service.db.models import Event, Hypothesis, Prediction
from service.llm import LLM
from service.llm.prompts import prediction_gen_messages, prediction_resolve_messages
from service.params.resolver import Params
from service.params.spec import LEAN_LABELS

_ELIGIBLE = {"likely", "well-supported", "established"}


async def generate_predictions(session: AsyncSession, llm: LLM, params: Params) -> int:
    rate = params.f("prediction_generation_rate")
    horizon = params.f("prediction_horizon_days")
    model = params.get("consolidation_model")
    created = 0

    hyps = (await session.execute(select(Hypothesis).where(Hypothesis.level != "state"))).scalars().all()
    for h in hyps:
        if h.lean_cache not in _ELIGIBLE:
            continue
        has_open = (await session.execute(
            select(Prediction).where(Prediction.hypothesis_id == h.id,
                                     Prediction.status == "open").limit(1)
        )).scalar_one_or_none()
        if has_open or random.random() > rate:
            continue
        observed = await _observed_name(session, h)
        data = await llm.complete_json(
            prediction_gen_messages(observed, h.statement, h.level, h.lean_cache),
            model=model, temperature=0.3)
        text = (data or {}).get("prediction")
        if not text or str(text).lower() == "null":
            continue
        hd = float((data or {}).get("horizon_days") or horizon)
        session.add(Prediction(hypothesis_id=h.id, statement=str(text),
                               horizon_at=datetime.now(timezone.utc) + timedelta(days=hd)))
        created += 1
    await session.commit()
    return created


async def resolve_open_predictions(session: AsyncSession, llm: LLM, params: Params,
                                   *, max_checks: int = 20) -> int:
    """Check open predictions against observations recorded since they were made."""
    model = params.get("consolidation_model")
    resolved = 0
    opens = (await session.execute(
        select(Prediction).where(Prediction.status == "open").limit(max_checks)
    )).scalars().all()

    for pred in opens:
        # most recent event since the prediction was made (cheap heuristic signal)
        ev = (await session.execute(
            select(Event).where(Event.occurred_at >= pred.made_at)
            .order_by(Event.occurred_at.desc()).limit(1)
        )).scalar_one_or_none()
        if ev is None:
            continue
        data = await llm.complete_json(
            prediction_resolve_messages(pred.statement, ev.content[:1000]),
            model=model, temperature=0.1)
        verdict = (data or {}).get("verdict", "inconclusive")
        if verdict not in {"confirmed", "violated"}:
            continue
        hyp = (await session.execute(
            select(Hypothesis).where(Hypothesis.id == pred.hypothesis_id)
        )).scalar_one_or_none()
        if hyp is None:
            continue
        relation = "supports" if verdict == "confirmed" else "rebutting"
        await repo.add_evidence(
            session, hypothesis_id=hyp.id, event_id=ev.id, relation=relation,
            strength="strong", excerpt=ev.content[:200],
            rationale=f"prediction {verdict}: {pred.statement}",
            source=f"voe:{verdict}", occurred_at=ev.occurred_at, contexts=["prediction"],
        )
        pred.status = verdict
        pred.resolved_event_id = ev.id
        await repo.recompute_hypothesis(session, hyp, params)
        resolved += 1
    await session.commit()
    return resolved


async def _observed_name(session: AsyncSession, hyp: Hypothesis) -> str:
    from service.db.models import Entity, Representation
    row = (await session.execute(
        select(Entity.canonical_name)
        .join(Representation, Representation.observed_entity_id == Entity.id)
        .where(Representation.id == hyp.representation_id)
    )).scalar_one_or_none()
    return row or "the entity"
