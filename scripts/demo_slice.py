"""Live vertical slice (no database): conversation -> LLM extraction -> clustering
-> deterministic belief engine -> qualitative belief report.

Run:  .venv/Scripts/python scripts/demo_slice.py
Needs MNEMOSYNE_OPENROUTER_API_KEY in .env.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:  # make the report render cleanly on Windows consoles (cp1252)
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from service.belief import Atom, compute_opinion, opinion_to_labels  # noqa: E402
from service.config import get_settings  # noqa: E402
from service.ingest import Event, extract_observations  # noqa: E402
from service.llm import LLM  # noqa: E402
from service.params import Params  # noqa: E402

NOW = datetime.now(timezone.utc)

# (speaker, text, days_ago)
CONVERSATION = [
    ("user", "Had a 1:1 with Alice today. She's leading the Hermes project now, and honestly "
             "she's incredibly organized — every action item from last month was already done.", 30),
    ("user", "Alice shipped the v2 migration ahead of schedule again. She clearly cares a lot "
             "about getting the details right.", 18),
    ("user", "Bob mentioned in passing that Alice seemed kind of scattered in the planning "
             "meeting and lost track of a couple decisions. Secondhand though, so who knows.", 5),
    ("user", "Heard a rumor from a recruiter that Acme is pivoting to enterprise AI. Take it "
             "with a big grain of salt.", 3),
]


async def main() -> int:
    s = get_settings()
    if not s.openrouter_api_key:
        print("No OpenRouter key in .env"); return 1
    llm = LLM(s.openrouter_api_key, s.openrouter_base_url)
    params = Params()

    # cluster key -> (level, list[Atom]); also keep display metadata
    clusters: dict[tuple, list[Atom]] = defaultdict(list)
    cluster_level: dict[tuple, str] = {}
    cluster_entity: dict[tuple, str] = {}
    cluster_excerpts: dict[tuple, list[str]] = defaultdict(list)

    for i, (speaker, text, days) in enumerate(CONVERSATION):
        ev = Event(source="hermes_chat", content=text, speaker=speaker,
                   occurred_at=NOW - timedelta(days=days))
        obs = await extract_observations(llm, ev, params, event_id=f"e{i}")
        print(f"\n--- turn {i} ({days}d ago): extracted {len(obs)} observation(s) ---")
        for o in obs:
            print(f"   [{o.observed}/{o.level}] {o.relation}/{o.strength}: {o.hypothesis}")
            key = (o.observed.strip().lower(), o.level, o.hypothesis.strip().lower())
            cluster_level[key] = o.level
            cluster_entity[key] = o.observed.strip()
            cluster_excerpts[key].append(f"{o.relation}: “{o.excerpt}”")
            clusters[key].append(Atom(
                id=f"e{i}:{len(clusters[key])}", relation=o.relation, strength=o.strength,
                source_id=o.source_id, event_id=o.event_id, occurred_at=o.occurred_at,
                target_atom_id=None,
            ))

    # --- belief report -------------------------------------------------------
    print("\n" + "=" * 68)
    print("BELIEF REPORT (derived deterministically from extracted evidence)")
    print("=" * 68)
    by_entity: dict[str, list[tuple]] = defaultdict(list)
    for key, atoms in clusters.items():
        level = cluster_level[key]
        op = compute_opinion(atoms, params, level=level, now=NOW)
        lab = opinion_to_labels(op, params, level=level)
        by_entity[cluster_entity[key]].append((key, level, op, lab))

    for entity in sorted(by_entity):
        print(f"\n# {entity}")
        for key, level, op, lab in sorted(by_entity[entity], key=lambda x: -x[3].expected):
            _, _, hyp = key
            print(f"  • {hyp}")
            print(f"      {lab.lean} ({lab.volume}) · status={lab.status} · "
                  f"[b={op.belief:.2f} d={op.disbelief:.2f} u={op.uncertainty:.2f}] "
                  f"· {op.n_support}+/{op.n_oppose}- across {op.n_sources} src, "
                  f"{op.distinct_contexts} ctx")
            for ex in cluster_excerpts[key][:3]:
                print(f"        - {ex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
