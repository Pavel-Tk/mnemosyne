"""Evidence atoms -> subjective-logic opinion (belief, disbelief, uncertainty).

This is the heart of the Bayesian-qualitative engine. It is pure and deterministic:
given the same atoms + params + reference time, it always returns the same opinion.

Pipeline (all knobs come from the Params registry):
  1. base weight per strength tier
  2. exponential time-decay by McAdams level (half-life)
  3. single-observation cap per atom
  4. undercutting -> trust-discount the targeted atom's weight (raises uncertainty,
     never adds disbelief)
  5. correlated-source fusion (average within a source/time cluster; sum across
     independent clusters) so correlated mentions don't double-count
  6. bias-guard multipliers on opposing mass (default neutral)
  7. opinion: b=r/(r+s+W), d=s/(r+s+W), u=W/(r+s+W)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Optional

from service.params.resolver import Params
from service.params.spec import half_life_param_for_level

SUPPORT = {"supports"}
OPPOSE = {"undermining", "rebutting"}
UNDERCUT = "undercutting"
CONTEXTUALIZE = "contextualizes"

_STRENGTHS = {"weak", "moderate", "strong"}


@dataclass
class Atom:
    """A classified piece of evidence linking an event to a hypothesis."""

    id: str
    relation: str           # supports | undermining | rebutting | undercutting | contextualizes
    strength: str           # weak | moderate | strong
    source_id: str = ""     # for correlation/independence grouping (e.g. email thread, person)
    event_id: str = ""
    occurred_at: Optional[datetime] = None
    target_atom_id: Optional[str] = None  # for undercutting: the atom it discounts
    valid: bool = True      # JTMS: invalidated atoms are excluded

    def __post_init__(self):
        if self.strength not in _STRENGTHS:
            raise ValueError(f"bad strength {self.strength!r}")


@dataclass
class Opinion:
    belief: float
    disbelief: float
    uncertainty: float
    # diagnostics (for cards, evaluator explanations, debugging)
    r: float = 0.0          # positive evidence mass
    s: float = 0.0          # negative evidence mass
    n_support: int = 0
    n_oppose: int = 0
    n_sources: int = 0
    distinct_contexts: int = 0

    @property
    def expected(self) -> float:
        # filled by labels using base_rate; kept here for convenience tests
        return self.belief + 0.5 * self.uncertainty


def _now(now: Optional[datetime]) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    return now if now.tzinfo else now.replace(tzinfo=timezone.utc)


def _strength_weight(p: Params, strength: str) -> float:
    return {
        "weak": p.f("strength_weight_weak"),
        "moderate": p.f("strength_weight_moderate"),
        "strong": p.f("strength_weight_strong"),
    }[strength]


def _decay_factor(p: Params, level: str, age_days: float) -> float:
    if not p.b("decay_enabled") or p.get("decay_function") == "none":
        return 1.0
    half_life = p.f(half_life_param_for_level(level))
    factor = 0.5 ** (max(0.0, age_days) / half_life)
    return max(p.f("decay_floor"), factor)


def _context_bucket(at: Optional[datetime], window_hours: float) -> int:
    if at is None or window_hours <= 0:
        return 0
    return int(at.timestamp() // (window_hours * 3600.0))


def compute_opinion(
    atoms: Iterable[Atom],
    params: Params,
    *,
    level: str = "trait",
    now: Optional[datetime] = None,
) -> Opinion:
    p = params
    ref = _now(now)
    live = [a for a in atoms if a.valid]

    # --- per-atom effective weight (base * decay) ----------------------------
    eff: dict[str, float] = {}
    for a in live:
        if a.relation == UNDERCUT:
            continue  # undercuts don't carry mass; they discount their target
        base = _strength_weight(p, a.strength)
        if a.relation == CONTEXTUALIZE:
            infl = p.f("contextualizes_influence")
            if infl <= 0:
                continue
            base = base * infl
        age_days = (ref - a.occurred_at).total_seconds() / 86400.0 if a.occurred_at else 0.0
        eff[a.id] = base * _decay_factor(p, level, age_days)

    # --- undercutting: trust-discount the targeted evidence ------------------
    # A specific target_atom_id discounts just that atom; an undercut with no
    # target discounts ALL supporting atoms in this hypothesis ("don't trust the
    # evidence for this claim"). Either way it removes mass -> raises uncertainty,
    # never adds disbelief.
    udf = p.f("undercutting_discount_factor")
    support_ids = [a.id for a in live if a.relation in SUPPORT and a.id in eff]
    for a in live:
        if a.relation != UNDERCUT:
            continue
        if a.target_atom_id and a.target_atom_id in eff:
            eff[a.target_atom_id] *= udf
        elif not a.target_atom_id:
            for sid in support_ids:
                eff[sid] *= udf

    # --- correlated-source fusion (single-observation cap per source) --------
    win = p.f("fusion_correlation_window_hours")
    mode = p.get("correlated_fusion_mode")
    cap = p.f("single_observation_cap")

    def fuse(side_atoms: list[Atom]) -> tuple[float, list[Atom]]:
        clusters: dict[tuple, list[float]] = {}
        for a in side_atoms:
            key = (a.source_id or a.id, _context_bucket(a.occurred_at, win))
            clusters.setdefault(key, []).append(eff[a.id])
        total = 0.0
        for weights in clusters.values():
            cluster_val = (sum(weights) / len(weights)) if mode == "average" else sum(weights)
            total += min(cap, cluster_val)  # one observation (source) is capped
        return total, side_atoms

    support_atoms = [a for a in live if a.id in eff and (a.relation in SUPPORT or a.relation == CONTEXTUALIZE)]
    oppose_atoms = [a for a in live if a.id in eff and a.relation in OPPOSE]

    # primacy bias guard (default off): bump earliest atom on each side
    primacy = p.f("primacy_weight")
    if primacy > 0:
        for side in (support_atoms, oppose_atoms):
            dated = [a for a in side if a.occurred_at]
            if dated:
                first = min(dated, key=lambda a: a.occurred_at)
                eff[first.id] *= (1.0 + primacy)

    r, _ = fuse(support_atoms)
    s, _ = fuse(oppose_atoms)

    # bias-guard multipliers on opposing mass (defaults neutral = 1.0)
    s *= p.f("disconfirming_weight_ratio") * p.f("negativity_multiplier")

    W = p.f("prior_weight_W")
    denom = r + s + W
    b, d, u = r / denom, s / denom, W / denom

    distinct_contexts = len({_context_bucket(a.occurred_at, p.f("distinct_context_window_hours"))
                             for a in support_atoms})
    n_sources = len({a.source_id or a.id for a in (support_atoms + oppose_atoms)})

    return Opinion(
        belief=b, disbelief=d, uncertainty=u, r=r, s=s,
        n_support=len(support_atoms), n_oppose=len(oppose_atoms),
        n_sources=n_sources, distinct_contexts=distinct_contexts,
    )
