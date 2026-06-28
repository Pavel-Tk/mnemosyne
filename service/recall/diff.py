"""Proactive belief diffs: surface what just CHANGED (new belief, shifted lean,
newly contested) so the agent sees the 'mind map' updating, not just static cards.
Built from the ingest change-set; gated by salience + a per-turn cap.
"""

from __future__ import annotations

from service.ingest.pipeline import BeliefChange
from service.params.resolver import Params
from service.params.spec import LEAN_LABELS


def _idx(lean: str) -> int:
    return LEAN_LABELS.index(lean) if lean in LEAN_LABELS else 0


def build_diff(changes: list[BeliefChange], params: Params) -> list[str]:
    if not params.b("proactivity_enabled"):
        return []
    sal = params.f("diff_salience_threshold")
    msgs: list[tuple[float, str]] = []

    for c in changes:
        after = c.after
        if c.created:
            # a brand-new belief is salient if it isn't bottom-of-the-barrel speculative-thin
            if _idx(after["lean"]) >= 1 or after["volume"] == "contested":
                msgs.append((0.6, f"✨ new: {c.statement} — {after['lean']}"
                                  f"{_vol(after)}"))
            continue
        before = c.before or {}
        # newly contested
        if before.get("volume") != "contested" and after["volume"] == "contested":
            msgs.append((1.0, f"⚠ now contested: {c.statement} "
                              f"(was {before.get('lean','?')}, evidence now points both ways)"))
            continue
        # lean shift beyond salience threshold
        de = abs(after.get("expected", 0.0) - before.get("expected", 0.0))
        if before.get("lean") != after["lean"] and de >= sal:
            direction = "↑" if _idx(after["lean"]) > _idx(before.get("lean", "")) else "↓"
            msgs.append((de, f"{direction} {c.statement}: {before.get('lean','?')} "
                            f"→ {after['lean']}{_vol(after)}"))

    msgs.sort(key=lambda m: m[0], reverse=True)
    return [m for _, m in msgs[: params.i("max_diffs_per_turn")]]


def _vol(state: dict) -> str:
    return "" if state["volume"] == "solid" else f" ({state['volume']})"


def format_diff(msgs: list[str]) -> str:
    if not msgs:
        return ""
    return "Memory updates this turn:\n" + "\n".join(f"  {m}" for m in msgs)
