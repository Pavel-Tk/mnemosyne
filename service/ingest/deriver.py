"""Ingest-time deriver: an Event -> classified evidence observations (via the LLM).

The LLM only extracts + classifies. This module validates/normalizes its output
into `Observation`s against the allowed vocabulary (from the params registry), so
malformed or out-of-vocab items are dropped rather than corrupting the graph.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from service.ingest.envelope import Event
from service.llm import LLM
from service.llm.prompts import extraction_messages
from service.params.resolver import Params
from service.params.spec import LEVELS

_RELATIONS = {"supports", "undermining", "rebutting", "undercutting", "contextualizes"}
_STRENGTHS = {"weak", "moderate", "strong"}
_TYPES = {"person", "project", "company", "concept"}


@dataclass
class Observation:
    observed: str
    type: str
    level: str
    hypothesis: str        # canonical "Entity — predicate"
    relation: str
    strength: str
    excerpt: str
    rationale: str
    target: Optional[str]  # for undercutting: the hypothesis it discounts
    # provenance (filled from the event)
    source_id: str
    event_id: str
    occurred_at: datetime


async def extract_observations(
    llm: LLM, event: Event, params: Params, *, event_id: Optional[str] = None
) -> list[Observation]:
    eid = event_id or str(uuid.uuid4())
    model = params.get("extractor_model")
    temp = params.f("extractor_temperature")
    max_atoms = params.i("max_atoms_per_event")
    allowed_rel = set(params.get("enabled_relation_types"))

    msgs = extraction_messages(event.speaker, event.content)
    data = await llm.complete_json(msgs, model=model, temperature=temp)

    raw = data.get("observations", []) if isinstance(data, dict) else []
    out: list[Observation] = []
    for o in raw:
        if not isinstance(o, dict):
            continue
        rel = str(o.get("relation", "")).strip().lower()
        strength = str(o.get("strength", "")).strip().lower()
        level = str(o.get("level", "")).strip().lower()
        etype = str(o.get("type", "")).strip().lower()
        observed = str(o.get("observed", "")).strip()
        hyp = str(o.get("hypothesis", "")).strip()
        if rel not in _RELATIONS or rel not in allowed_rel:
            continue
        if strength not in _STRENGTHS or level not in LEVELS or etype not in _TYPES:
            continue
        if not observed or not hyp:
            continue
        out.append(Observation(
            observed=observed, type=etype, level=level, hypothesis=hyp,
            relation=rel, strength=strength,
            excerpt=str(o.get("excerpt", "")).strip(),
            rationale=str(o.get("rationale", "")).strip(),
            target=(str(o.get("target")).strip() if o.get("target") else None),
            source_id=_source_key(event), event_id=eid, occurred_at=event.occurred_at,
        ))
        if len(out) >= max_atoms:
            break
    return out


def _source_key(event: Event) -> str:
    """Correlation key for independence/fusion: the speaker is the source of signal."""
    return f"{event.source}:{event.speaker}"
