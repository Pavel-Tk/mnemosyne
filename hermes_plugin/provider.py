"""Mnemosyne MemoryProvider for the Hermes agent.

Wires Hermes's lifecycle to the local Mnemosyne service:
  prefetch()   -> inject always-loaded belief cards + proactive 'memory updates' diff
  sync_turn()  -> ingest the turn (chat + tool results) into the belief graph
  tools        -> memory_query / memory_list_entities / memory_inspect_belief
  on_session_end -> trigger dream-time consolidation

Slow calls run on daemon threads so the agent loop never blocks.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.memory_provider import MemoryProvider  # provided by the Hermes runtime

from .client import MnemosyneClient

logger = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:8077"

QUERY_SCHEMA = {
    "name": "memory_query",
    "description": ("Ask Mnemosyne what is known about a person/project/company/concept. "
                    "Returns a grounded, deliberately-hedged answer (beliefs are uncertain and "
                    "cited). Use for 'what do I know about X' or 'what does X think about Y'."),
    "parameters": {
        "type": "object",
        "properties": {
            "observed": {"type": "string", "description": "Entity name to ask about."},
            "query": {"type": "string", "description": "The question about that entity."},
        },
        "required": ["observed", "query"],
    },
}
LIST_SCHEMA = {
    "name": "memory_list_entities",
    "description": "List the people/projects/companies/concepts Mnemosyne is tracking.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}
INSPECT_SCHEMA = {
    "name": "memory_inspect_belief",
    "description": ("Show the evidence and subjective-logic opinion behind a belief "
                    "(by hypothesis id, from a prior memory_query result)."),
    "parameters": {
        "type": "object",
        "properties": {"hypothesis_id": {"type": "string"}},
        "required": ["hypothesis_id"],
    },
}


class MnemosyneMemoryProvider(MemoryProvider):
    def __init__(self):
        self._client: Optional[MnemosyneClient] = None
        self._url = DEFAULT_URL
        self._session_id = ""
        self._skipped = False
        self._prefetch_result = ""
        self._pending_diff = ""
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return "mnemosyne"

    def is_available(self) -> bool:
        # No network here — just confirm we have a configured URL.
        return bool(self._resolve_url())

    def _resolve_url(self, hermes_home: str = "") -> str:
        import os
        if hermes_home:
            cfg = Path(hermes_home) / "mnemosyne.json"
            if cfg.exists():
                try:
                    return json.loads(cfg.read_text()).get("service_url", DEFAULT_URL)
                except Exception:
                    pass
        return os.environ.get("MNEMOSYNE_SERVICE_URL", DEFAULT_URL)

    def initialize(self, session_id: str, **kwargs) -> None:
        agent_context = kwargs.get("agent_context", "")
        platform = kwargs.get("platform", "cli")
        if agent_context in {"cron", "flush"} or platform == "cron":
            self._skipped = True
            return
        self._session_id = session_id
        self._url = self._resolve_url(kwargs.get("hermes_home", ""))
        self._client = MnemosyneClient(self._url)

    # --- recall side --------------------------------------------------------
    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if self._skipped:
            return ""
        with self._lock:
            parts = [p for p in (self._pending_diff, self._prefetch_result) if p]
            self._pending_diff = ""
            return "\n\n".join(parts)

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        if self._skipped or self._client is None:
            return
        threading.Thread(target=self._do_recall, daemon=True).start()

    def _do_recall(self) -> None:
        try:
            cards = self._client.recall().get("cards_text", "")
            with self._lock:
                self._prefetch_result = cards
        except Exception as e:
            logger.debug("mnemosyne recall failed: %s", e)

    # --- ingest side --------------------------------------------------------
    def sync_turn(self, user_content: str, assistant_content: str, *,
                  session_id: str = "", messages: Optional[List[Dict[str, Any]]] = None) -> None:
        if self._skipped or self._client is None:
            return

        def _run():
            try:
                res = self._client.ingest_turn(user_content, assistant_content,
                                               session_id=session_id, messages=messages)
                diff = res.get("diff_text", "")
                if diff:
                    with self._lock:
                        self._pending_diff = diff
            except Exception as e:
                logger.debug("mnemosyne ingest failed: %s", e)

        threading.Thread(target=_run, daemon=True).start()

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        if self._skipped or self._client is None:
            return
        threading.Thread(target=lambda: self._safe(self._client.dream), daemon=True).start()

    @staticmethod
    def _safe(fn):
        try:
            fn()
        except Exception as e:
            logger.debug("mnemosyne background call failed: %s", e)

    # --- tools --------------------------------------------------------------
    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        if self._skipped:
            return []
        return [QUERY_SCHEMA, LIST_SCHEMA, INSPECT_SCHEMA]

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        if self._client is None:
            return json.dumps({"error": "mnemosyne not initialized"})
        try:
            if tool_name == "memory_query":
                return json.dumps(self._client.query(args["observed"], args["query"]))
            if tool_name == "memory_list_entities":
                return json.dumps(self._client.entities())
            if tool_name == "memory_inspect_belief":
                return json.dumps(self._client.hypothesis(args["hypothesis_id"]))
        except Exception as e:
            return json.dumps({"error": str(e)})
        return json.dumps({"error": f"unknown tool {tool_name}"})

    # --- config -------------------------------------------------------------
    def get_config_schema(self) -> List[Dict[str, Any]]:
        return [{
            "key": "service_url",
            "description": "URL of the local Mnemosyne service",
            "default": DEFAULT_URL,
        }]

    def save_config(self, values: Dict[str, Any], hermes_home: str) -> None:
        cfg = Path(hermes_home) / "mnemosyne.json"
        existing = {}
        if cfg.exists():
            try:
                existing = json.loads(cfg.read_text())
            except Exception:
                pass
        existing.update(values)
        cfg.write_text(json.dumps(existing, indent=2))
