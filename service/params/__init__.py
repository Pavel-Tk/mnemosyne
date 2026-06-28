"""Tunable parameter interface.

Every behavioral constant in the pipeline is declared in `spec.PARAMS` and read
only through `resolver.Params` — never as a literal. This is the surface the
external eval/auto-tuning layer reads (`GET /params`) and adjusts (`PATCH /params`)
hierarchically (global -> entity_type -> person), with versioning + guardrails.
"""

from service.params.resolver import Params, default_params  # noqa: F401
from service.params.spec import PARAMS, ParamSpec  # noqa: F401
