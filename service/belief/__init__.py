"""The deterministic belief engine.

The LLM never scores. It only extracts evidence atoms and classifies each
(relation + strength). This package turns a set of classified atoms into a
subjective-logic opinion (belief / disbelief / uncertainty) and then into the
2D qualitative labels (lean x volume) — all deterministically, so the same
evidence always yields the same label.
"""

from service.belief.subjective_logic import Atom, Opinion, compute_opinion  # noqa: F401
from service.belief.labels import Labels, opinion_to_labels  # noqa: F401
