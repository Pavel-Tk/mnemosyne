"""The general event envelope — every source normalizes to this one shape, so the
whole pipeline downstream is source-agnostic. v1 taps Hermes only; future pollers
(email, calendar, docs) just emit the same Event.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional


@dataclass
class Event:
    source: str                     # hermes_chat | hermes_tool | email | calendar | ...
    content: str
    speaker: str = "user"           # who produced this content (for source attribution)
    source_ref: str = ""
    type: str = "message"
    occurred_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    raw: dict[str, Any] = field(default_factory=dict)


def normalize_hermes_turn(
    user_content: str,
    assistant_content: str,
    *,
    session_id: str = "",
    messages: Optional[list[dict[str, Any]]] = None,
    self_name: str = "user",
    occurred_at: Optional[datetime] = None,
) -> list[Event]:
    """Turn a Hermes `sync_turn` payload into events.

    The user message is the primary signal. Tool results in `messages` (emails,
    calendar entries, docs the agent read) are captured as separate events so we
    ingest "everything Hermes touched", not just chat.
    """
    ts = occurred_at or datetime.now(timezone.utc)
    events: list[Event] = []
    if user_content and user_content.strip():
        events.append(Event(source="hermes_chat", content=user_content, speaker=self_name,
                            source_ref=session_id, type="user_message", occurred_at=ts))

    for m in messages or []:
        if m.get("role") == "tool" and m.get("content"):
            content = m["content"] if isinstance(m["content"], str) else str(m["content"])
            events.append(Event(
                source="hermes_tool", content=content, speaker="tool",
                source_ref=f"{session_id}:{m.get('name', m.get('tool_call_id', ''))}",
                type="tool_result", occurred_at=ts,
                raw={"tool": m.get("name", "")},
            ))
    return events
