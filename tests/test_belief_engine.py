"""Belief-engine correctness suite (pure; no infra required).

Runnable two ways:
  pytest tests/test_belief_engine.py
  python tests/test_belief_engine.py     # prints a report, exits non-zero on failure

Asserts the engine moves opinions/labels the way the design requires:
  - no evidence -> total uncertainty (speculative / thin)
  - one strong observation stays capped (single-observation caution)
  - corroboration across sources/contexts -> well-supported/established
  - contradiction -> contested (not flipped)
  - undercutting raises uncertainty, never adds disbelief
  - decay erodes stale confidence
  - correlated mentions from one source don't double-count
  - trait attribution cap (single context can't firm up a trait)
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone

# Allow running as a plain script from anywhere.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from service.belief import Atom, compute_opinion, opinion_to_labels  # noqa: E402
from service.params import Params  # noqa: E402

NOW = datetime(2026, 6, 27, tzinfo=timezone.utc)
P = Params()


def days_ago(n: float) -> datetime:
    return NOW - timedelta(days=n)


def atom(id, relation, strength, source, days, target=None):
    return Atom(id=id, relation=relation, strength=strength, source_id=source,
                event_id=id, occurred_at=days_ago(days), target_atom_id=target)


def _labels(atoms, level="trait"):
    op = compute_opinion(atoms, P, level=level, now=NOW)
    return op, opinion_to_labels(op, P, level=level)


def test_no_evidence_is_total_uncertainty():
    op, lab = _labels([])
    assert abs(op.uncertainty - 1.0) < 1e-9, op
    assert lab.lean == "speculative"
    assert lab.volume == "thin"
    assert lab.status == "UNDECIDED"


def test_single_strong_observation_is_capped():
    # One strong supporting atom from one source must NOT read as established.
    op, lab = _labels([atom("a1", "supports", "strong", "src1", 1)])
    assert lab.lean in ("plausible",), lab  # single_obs_max_lean = plausible
    assert lab.volume in ("thin", "solid"), lab
    assert op.disbelief == 0.0


def test_corroboration_across_sources_and_contexts():
    atoms = [
        atom("a1", "supports", "strong", "src1", 40),
        atom("a2", "supports", "strong", "src2", 20),
        atom("a3", "supports", "moderate", "src3", 2),
    ]
    op, lab = _labels(atoms)
    assert op.n_sources == 3
    assert op.distinct_contexts >= 2
    assert lab.lean in ("well-supported", "established"), lab
    assert lab.volume == "solid"
    assert lab.status == "ACCEPTED"


def test_contradiction_becomes_contested_not_flipped():
    atoms = [
        atom("a1", "supports", "strong", "src1", 30),
        atom("a2", "supports", "strong", "src2", 20),
        atom("a3", "rebutting", "strong", "src3", 5),
        atom("a4", "undermining", "strong", "src4", 3),
    ]
    op, lab = _labels(atoms)
    assert op.belief > 0.15 and op.disbelief > 0.15, op
    assert lab.volume == "contested", lab
    assert lab.status != "ACCEPTED", lab


def test_undercutting_raises_uncertainty_not_disbelief():
    base = [
        atom("a1", "supports", "strong", "src1", 10),
        atom("a2", "supports", "strong", "src2", 8),
    ]
    op_base, _ = _labels(base)
    undercut = base + [atom("u1", "undercutting", "strong", "src3", 6, target="a1")]
    op_uc, _ = _labels(undercut)
    assert op_uc.uncertainty > op_base.uncertainty, (op_base, op_uc)
    assert op_uc.belief < op_base.belief
    assert op_uc.disbelief == op_base.disbelief == 0.0


def test_decay_erodes_stale_confidence():
    recent, _ = _labels([atom("a1", "supports", "strong", "src1", 1),
                         atom("a2", "supports", "strong", "src2", 1)])
    # 'state' decays fast (half-life ~14d); 600 days should gut it.
    stale, _ = _labels([atom("b1", "supports", "strong", "src1", 600),
                        atom("b2", "supports", "strong", "src2", 600)], level="state")
    assert stale.belief < recent.belief
    assert stale.uncertainty > recent.uncertainty


def test_correlated_source_does_not_double_count():
    one_source = [atom(f"a{i}", "supports", "strong", "samesrc", 1) for i in range(5)]
    many_sources = [atom(f"b{i}", "supports", "strong", f"src{i}", 1 + i * 5) for i in range(5)]
    op_one, _ = _labels(one_source)
    op_many, _ = _labels(many_sources)
    assert op_one.belief < op_many.belief, (op_one.belief, op_many.belief)


def test_trait_needs_multiple_contexts():
    # Many strong supports but all in ONE context window + one source -> capped.
    atoms = [atom(f"a{i}", "supports", "strong", "src1", 1) for i in range(4)]
    op, lab = _labels(atoms, level="trait")
    assert op.distinct_contexts == 1
    assert lab.lean == "plausible", lab  # trait_uncorroborated_lean_cap


ALL = [v for k, v in sorted(globals().items()) if k.startswith("test_")]


def _main():
    failures = []
    for fn in ALL:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failures.append((fn.__name__, e))
            print(f"FAIL  {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failures.append((fn.__name__, e))
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(ALL) - len(failures)}/{len(ALL)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_main())
