"""Opinion -> 2D qualitative labels (lean x volume) + argumentation status.

Deterministic mapping. No probabilities are surfaced; the LLM is never involved.
Cognitive caps (single-observation, trait attribution) are applied here so a
thinly-evidenced belief can never *look* more certain than it is.
"""

from __future__ import annotations

from dataclasses import dataclass

from service.belief.subjective_logic import Opinion
from service.params.resolver import Params
from service.params.spec import LEAN_LABELS


@dataclass
class Labels:
    lean: str          # speculative | plausible | likely | well-supported | established
    volume: str        # thin | solid | contested
    status: str        # ACCEPTED | UNDECIDED | REJECTED
    expected: float    # E = b + a*u (internal, for ranking; not a surfaced probability)

    def short(self) -> str:
        vol = "" if self.volume == "solid" else f" ({self.volume})"
        return f"{self.lean}{vol}"


def _lean_index(expected: float, thresholds: list[float]) -> int:
    idx = 0
    for t in thresholds:
        if expected >= t:
            idx += 1
        else:
            break
    return min(idx, len(LEAN_LABELS) - 1)


def _cap_index(idx: int, cap_label: str) -> int:
    return min(idx, LEAN_LABELS.index(cap_label))


def opinion_to_labels(op: Opinion, params: Params, *, level: str = "trait") -> Labels:
    p = params
    a = p.f("base_rate_a")
    expected = op.belief + a * op.uncertainty

    idx = _lean_index(expected, list(p.get("lean_thresholds")))

    # --- cognitive caps ------------------------------------------------------
    # Single-observation caution: one source can't push past the cap.
    if op.n_sources <= 1:
        idx = _cap_index(idx, p.get("single_obs_max_lean"))
    # Attribution (covariation): a trait needs corroboration across contexts.
    if level == "trait" and op.distinct_contexts < p.i("trait_min_distinct_contexts"):
        idx = _cap_index(idx, p.get("trait_uncorroborated_lean_cap"))

    lean = LEAN_LABELS[idx]

    # --- volume / contestedness ---------------------------------------------
    if min(op.belief, op.disbelief) >= p.f("contested_conflict_threshold"):
        volume = "contested"
    elif op.uncertainty >= p.f("uncertainty_thin_threshold"):
        volume = "thin"
    else:
        volume = "solid"

    # --- argumentation status (honest UNDECIDED) -----------------------------
    # Decided from evidence MASS, not the projected value, so total ignorance
    # (b=d=0) reads as UNDECIDED rather than REJECTED.
    if volume == "contested":
        status = "UNDECIDED"
    elif op.belief >= p.f("accepted_threshold"):
        status = "ACCEPTED"
    elif op.disbelief >= p.f("rejected_threshold"):
        status = "REJECTED"
    else:
        status = "UNDECIDED"

    return Labels(lean=lean, volume=volume, status=status, expected=expected)
