"""Parameter resolution.

`Params` is the read interface the whole pipeline uses — never literals. In
Phase 0 it returns registry defaults plus an optional in-memory override map. In
Phase 6 the override map is backed by the DB and resolved hierarchically
(person -> entity_type -> global). The call sites do not change.
"""

from __future__ import annotations

from typing import Any, Optional

from service.params.spec import PARAMS


def default_params() -> dict[str, Any]:
    return {name: spec.default for name, spec in PARAMS.items()}


class Params:
    """Resolved, read-only view of pipeline parameters for one scope.

    Parameters
    ----------
    overrides:
        Flat name->value map already resolved for the relevant scope (e.g. a
        person's effective config). Unknown/None values fall back to the
        registry default. Phase 6 builds this from `parameter_overrides`.
    """

    def __init__(self, overrides: Optional[dict[str, Any]] = None):
        self._overrides = overrides or {}

    def get(self, name: str) -> Any:
        if name not in PARAMS:
            raise KeyError(f"unknown parameter {name!r}")
        if name in self._overrides and self._overrides[name] is not None:
            return self._overrides[name]
        return PARAMS[name].default

    # ergonomic typed accessors -------------------------------------------------
    def f(self, name: str) -> float:
        return float(self.get(name))

    def i(self, name: str) -> int:
        return int(self.get(name))

    def b(self, name: str) -> bool:
        return bool(self.get(name))

    def __getitem__(self, name: str) -> Any:
        return self.get(name)
