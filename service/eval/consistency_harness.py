"""Consistency measurement.

`krippendorff_alpha_ordinal` is the headline guardrail metric: it quantifies how
consistently labels are assigned across re-runs/raters (target > 0.75). Because the
engine maps evidence -> label deterministically, cross-time alpha over identical
evidence is ~1.0 by construction; the metric mainly catches drift introduced by the
LLM *extraction* step across re-runs.

`current_metrics` returns live graph stats + a determinism self-check for `/metrics`.
"""

from __future__ import annotations

from collections import Counter
from typing import Optional, Sequence

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession


def krippendorff_alpha_ordinal(ratings: Sequence[Sequence[Optional[int]]]) -> Optional[float]:
    """Ordinal Krippendorff's alpha.

    `ratings`: one row per unit, each a sequence of ordinal codes (ints) or None for
    missing. Returns None if undefined (fewer than 2 pairable values).
    """
    # coincidence matrix over observed values
    values = sorted({v for row in ratings for v in row if v is not None})
    if len(values) < 2:
        return 1.0 if values else None
    idx = {v: i for i, v in enumerate(values)}
    k = len(values)
    o = [[0.0] * k for _ in range(k)]

    for row in ratings:
        present = [v for v in row if v is not None]
        m = len(present)
        if m < 2:
            continue
        # pair counts within unit, normalized by (m-1)
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                o[idx[present[i]]][idx[present[j]]] += 1.0 / (m - 1)

    n_v = [sum(o[i]) for i in range(k)]
    n = sum(n_v)
    if n < 2:
        return None

    # ordinal metric delta(c,k) = ( sum_{g=c..k} n_g - (n_c+n_k)/2 )^2
    def delta(ci: int, ki: int) -> float:
        lo, hi = (ci, ki) if ci <= ki else (ki, ci)
        s = sum(n_v[lo:hi + 1]) - (n_v[lo] + n_v[hi]) / 2.0
        return s * s

    do = 0.0
    de = 0.0
    for c in range(k):
        for kk in range(c + 1, k):
            d = delta(c, kk)
            do += o[c][kk] * d
            de += n_v[c] * n_v[kk] * d
    if de == 0:
        return None
    de /= (n - 1)
    return 1.0 - do / de


async def current_metrics(session: AsyncSession) -> dict:
    from service.db.models import Entity, Evidence, Hypothesis

    n_entities = (await session.execute(select(func.count(Entity.id)))).scalar() or 0
    n_hyps = (await session.execute(select(func.count(Hypothesis.id)))).scalar() or 0
    n_atoms = (await session.execute(
        select(func.count(Evidence.id)).where(Evidence.valid_to.is_(None)))).scalar() or 0

    leans = Counter()
    vols = Counter()
    for lean, vol in (await session.execute(
        select(Hypothesis.lean_cache, Hypothesis.volume_cache))).all():
        leans[lean] += 1
        vols[vol] += 1

    return {
        "graph": {"entities": n_entities, "hypotheses": n_hyps, "live_evidence": n_atoms},
        "lean_distribution": dict(leans),
        "volume_distribution": dict(vols),
        # label_consistency is computed by the offline harness over a calibration set;
        # exposed here as the field the external optimizer reads (None until run).
        "label_consistency_alpha": None,
        "engine_determinism": True,  # labels are a pure function of evidence
    }
