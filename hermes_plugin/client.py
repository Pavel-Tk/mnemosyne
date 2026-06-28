"""Thin synchronous HTTP client to the local Mnemosyne service.

Kept dependency-light (httpx only) so it imports inside the Hermes runtime. All
calls are short; the provider wraps the slow ones in background threads.
"""

from __future__ import annotations

from typing import Any, Optional

import httpx


class MnemosyneClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8077", timeout: float = 30.0):
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    def _post(self, path: str, json: Optional[dict] = None) -> dict:
        with httpx.Client(timeout=self._timeout) as c:
            r = c.post(f"{self._base}{path}", json=json or {})
            r.raise_for_status()
            return r.json()

    def _get(self, path: str) -> Any:
        with httpx.Client(timeout=self._timeout) as c:
            r = c.get(f"{self._base}{path}")
            r.raise_for_status()
            return r.json()

    def health(self) -> bool:
        try:
            return bool(self._get("/health").get("ok"))
        except Exception:
            return False

    def ingest_turn(self, user_content: str, assistant_content: str, *,
                    session_id: str = "", messages: Optional[list] = None) -> dict:
        return self._post("/events", {
            "user_content": user_content, "assistant_content": assistant_content,
            "session_id": session_id, "messages": messages or [],
        })

    def recall(self) -> dict:
        return self._post("/recall", {})

    def query(self, observed: str, query: str) -> dict:
        return self._post("/query", {"observed": observed, "query": query})

    def entities(self) -> list:
        return self._get("/entities")

    def hypothesis(self, hypothesis_id: str) -> dict:
        return self._get(f"/hypotheses/{hypothesis_id}")

    def dream(self) -> dict:
        return self._post("/dream", {})
