"""Dream-time orchestration: the slow consolidation pass.

  1. recompute every belief at 'now' (applies time-decay -> stale beliefs lose confidence)
  2. consolidate near-duplicate hypotheses within a representation+level
  3. prune representations with no live evidence
  4. Violation-of-Expectation: resolve open predictions, then generate new ones
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from service.db.models import Evidence, Hypothesis, Representation
from service.db import repository as repo
from service.dream.predictions import generate_predictions, resolve_open_predictions
from service.llm import LLM
from service.params.resolver import Params


def _cos_dist(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na == 0 or nb == 0:
        return 1.0
    return 1.0 - float(va @ vb / (na * nb))


async def _recompute_all(session: AsyncSession, params: Params) -> int:
    hyps = (await session.execute(select(Hypothesis))).scalars().all()
    for h in hyps:
        await repo.recompute_hypothesis(session, h, params)
    await session.commit()
    return len(hyps)


async def _consolidate_hypotheses(session: AsyncSession, params: Params) -> int:
    max_dist = 1.0 - params.f("hypothesis_dedup_threshold")
    merged = 0
    reps = (await session.execute(select(Representation))).scalars().all()
    for rep in reps:
        hyps = (await session.execute(
            select(Hypothesis).where(Hypothesis.representation_id == rep.id)
        )).scalars().all()
        groups: dict[str, list[Hypothesis]] = defaultdict(list)
        for h in hyps:
            groups[h.level].append(h)
        for level_hyps in groups.values():
            keep_list: list[Hypothesis] = []
            for h in level_hyps:
                dup_of = None
                for k in keep_list:
                    if h.embedding and k.embedding and _cos_dist(h.embedding, k.embedding) <= max_dist:
                        dup_of = k
                        break
                if dup_of is None:
                    keep_list.append(h)
                else:
                    await session.execute(
                        update(Evidence).where(Evidence.hypothesis_id == h.id)
                        .values(hypothesis_id=dup_of.id))
                    await session.execute(delete(Hypothesis).where(Hypothesis.id == h.id))
                    merged += 1
    await session.commit()
    return merged


async def _prune_representations(session: AsyncSession, params: Params) -> int:
    min_ev = params.i("prune_representation_min_evidence")
    pruned = 0
    reps = (await session.execute(select(Representation))).scalars().all()
    for rep in reps:
        hyps = (await session.execute(
            select(Hypothesis.id).where(Hypothesis.representation_id == rep.id)
        )).scalars().all()
        live = 0
        for hid in hyps:
            live += (await session.execute(
                select(Evidence.id).where(Evidence.hypothesis_id == hid,
                                          Evidence.valid_to.is_(None))
            )).first() is not None
        if live < min_ev:
            for hid in hyps:
                await session.execute(delete(Evidence).where(Evidence.hypothesis_id == hid))
            await session.execute(delete(Hypothesis).where(Hypothesis.representation_id == rep.id))
            await session.execute(delete(Representation).where(Representation.id == rep.id))
            pruned += 1
    await session.commit()
    return pruned


async def run_dream(session: AsyncSession, llm: LLM, params: Params) -> dict:
    recomputed = await _recompute_all(session, params)
    merged = await _consolidate_hypotheses(session, params)
    resolved = await resolve_open_predictions(session, llm, params)
    generated = await generate_predictions(session, llm, params)
    pruned = await _prune_representations(session, params)
    # one more recompute so any VoE evidence is reflected in caches
    await _recompute_all(session, params)
    return {"recomputed": recomputed, "hypotheses_merged": merged,
            "predictions_resolved": resolved, "predictions_generated": generated,
            "representations_pruned": pruned}
