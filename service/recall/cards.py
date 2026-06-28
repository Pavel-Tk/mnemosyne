"""Compact, always-loaded belief cards: a few lines per active entity (top beliefs
+ lean), within a token budget. Full evidence/rationale is fetched on demand.
"""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from service.db.models import Entity, Hypothesis, Representation
from service.params.resolver import Params
from service.params.spec import LEAN_LABELS


def _lean_idx(lean: str) -> int:
    return LEAN_LABELS.index(lean) if lean in LEAN_LABELS else 0


async def build_cards(session: AsyncSession, observer_id: uuid.UUID, params: Params) -> list[dict]:
    min_lean = _lean_idx(params.get("card_min_lean"))
    levels = set(params.get("card_levels_included"))
    max_beliefs = params.i("card_max_beliefs")
    max_entities = params.i("max_active_entities")

    rows = (await session.execute(
        select(Entity, Hypothesis)
        .join(Representation, Representation.observed_entity_id == Entity.id)
        .join(Hypothesis, Hypothesis.representation_id == Representation.id)
        .where(Representation.observer_entity_id == observer_id)
    )).all()

    by_entity: dict[uuid.UUID, dict] = {}
    for ent, hyp in rows:
        if hyp.level not in levels:
            continue
        if _lean_idx(hyp.lean_cache) < min_lean and hyp.volume_cache != "contested":
            continue
        card = by_entity.setdefault(ent.id, {"name": ent.canonical_name, "type": ent.type,
                                             "beliefs": []})
        card["beliefs"].append({
            "statement": hyp.statement, "lean": hyp.lean_cache,
            "volume": hyp.volume_cache, "status": hyp.status_cache,
            "expected": hyp.opinion_cache.get("expected", 0.0),
        })

    cards = list(by_entity.values())
    for c in cards:
        c["beliefs"].sort(key=lambda b: b["expected"], reverse=True)
        # contested beliefs are interesting even if not top-ranked — keep them surfaced
        c["beliefs"] = c["beliefs"][:max_beliefs]
    cards.sort(key=lambda c: max((b["expected"] for b in c["beliefs"]), default=0.0), reverse=True)
    return cards[:max_entities]


def format_cards(cards: list[dict], params: Params) -> str:
    if not cards:
        return ""
    budget = params.i("card_token_budget") * 4  # ~4 chars/token
    out: list[str] = ["What I currently believe (uncertain, always updating):"]
    for c in cards:
        out.append(f"[{c['name']}]")
        for b in c["beliefs"]:
            vol = "" if b["volume"] == "solid" else f" ({b['volume']})"
            out.append(f"  · {b['statement']} — {b['lean']}{vol}")
    text = "\n".join(out)
    return text[:budget]
