"""SQLAlchemy data model.

The graph is modeled relationally: entities + typed relations, with recursive
traversal at query time. Confidence is NEVER ground truth — `hypotheses` cache
the derived opinion/labels, but the source of truth is the `evidence` atoms.

Bi-temporal: evidence carries both event time (`occurred_at`) and ingestion time
(`ingested_at`), and validity (`valid_from`/`valid_to`). Contradictions set
`valid_to` (JTMS retraction); rows are never hard-deleted.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

EMBED_DIM = 384  # BAAI/bge-small-en-v1.5


class Base(DeclarativeBase):
    pass


def _uuid() -> uuid.UUID:
    return uuid.uuid4()


def _pk() -> Mapped[uuid.UUID]:
    return mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)


# --- Entities (peers) -------------------------------------------------------
class Entity(Base):
    __tablename__ = "entities"

    id: Mapped[uuid.UUID] = _pk()
    type: Mapped[str] = mapped_column(String(32))  # person|project|company|concept|self
    canonical_name: Mapped[str] = mapped_column(String(512))
    aliases: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)
    summary: Mapped[str] = mapped_column(Text, default="")
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBED_DIM), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


# --- Representations (observer -> observed; nested theory of mind) -----------
class Representation(Base):
    __tablename__ = "representations"
    __table_args__ = (UniqueConstraint("observer_entity_id", "observed_entity_id"),)

    id: Mapped[uuid.UUID] = _pk()
    observer_entity_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("entities.id"))
    observed_entity_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("entities.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# --- Events (the normalized ingestion envelope; immutable log) --------------
class Event(Base):
    __tablename__ = "events"

    id: Mapped[uuid.UUID] = _pk()
    source: Mapped[str] = mapped_column(String(64))          # hermes_chat|hermes_tool|email|...
    source_ref: Mapped[str] = mapped_column(String(512), default="")
    actor_entity_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("entities.id"), nullable=True)
    type: Mapped[str] = mapped_column(String(64), default="message")
    content: Mapped[str] = mapped_column(Text)
    raw: Mapped[dict] = mapped_column(JSONB, default=dict)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBED_DIM), nullable=True)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# --- Hypotheses (beliefs; caches are derived, not truth) --------------------
class Hypothesis(Base):
    __tablename__ = "hypotheses"

    id: Mapped[uuid.UUID] = _pk()
    representation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("representations.id"))
    level: Mapped[str] = mapped_column(String(32))  # trait|goal|value|narrative|role|state|relation
    statement: Mapped[str] = mapped_column(Text)
    topic: Mapped[str] = mapped_column(String(256), default="")
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBED_DIM), nullable=True)
    # derived caches
    opinion_cache: Mapped[dict] = mapped_column(JSONB, default=dict)   # {b,d,u,...}
    lean_cache: Mapped[str] = mapped_column(String(32), default="speculative")
    volume_cache: Mapped[str] = mapped_column(String(32), default="thin")
    status_cache: Mapped[str] = mapped_column(String(16), default="UNDECIDED")
    verdict_cache: Mapped[dict] = mapped_column(JSONB, default=dict)   # evaluator explanation + cited atoms
    computed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    evidence: Mapped[list["Evidence"]] = relationship(back_populates="hypothesis")


# --- Evidence atoms (bi-temporal; JTMS-retractable) -------------------------
class Evidence(Base):
    __tablename__ = "evidence"

    id: Mapped[uuid.UUID] = _pk()
    hypothesis_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("hypotheses.id"))
    event_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("events.id"))
    relation: Mapped[str] = mapped_column(String(24))   # supports|undermining|rebutting|undercutting|contextualizes
    strength: Mapped[str] = mapped_column(String(16))   # weak|moderate|strong
    target_atom_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("evidence.id"), nullable=True)
    excerpt: Mapped[str] = mapped_column(Text, default="")
    rationale: Mapped[str] = mapped_column(Text, default="")
    contexts: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)
    source: Mapped[str] = mapped_column(String(128), default="")
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    valid_from: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    valid_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)  # NULL = live

    hypothesis: Mapped["Hypothesis"] = relationship(back_populates="evidence")


# --- Entity-entity relations (each backed by a hypothesis) ------------------
class Relation(Base):
    __tablename__ = "relations"

    id: Mapped[uuid.UUID] = _pk()
    src_entity_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("entities.id"))
    dst_entity_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("entities.id"))
    type: Mapped[str] = mapped_column(String(64))   # leads|colleague|works_at|...
    hypothesis_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("hypotheses.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# --- Predictions (Violation-of-Expectation) --------------------------------
class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[uuid.UUID] = _pk()
    hypothesis_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("hypotheses.id"))
    statement: Mapped[str] = mapped_column(Text)
    made_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    horizon_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="open")  # open|confirmed|violated
    resolved_event_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("events.id"), nullable=True)


# --- Parameter overrides + versions (registry defaults live in code) --------
class ParameterOverride(Base):
    __tablename__ = "parameter_overrides"
    __table_args__ = (UniqueConstraint("scope_type", "scope_id", "name"),)

    id: Mapped[uuid.UUID] = _pk()
    scope_type: Mapped[str] = mapped_column(String(16))   # global|entity_type|person
    scope_id: Mapped[str] = mapped_column(String(128), default="")  # ""|person:<uuid>|type:person
    name: Mapped[str] = mapped_column(String(128))
    value: Mapped[dict] = mapped_column(JSONB)  # {"v": ...} wrapper to allow any JSON type
    version_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("parameter_versions.id"), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class ParameterVersion(Base):
    __tablename__ = "parameter_versions"

    id: Mapped[uuid.UUID] = _pk()
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    scope_type: Mapped[str] = mapped_column(String(16))
    scope_id: Mapped[str] = mapped_column(String(128), default="")
    diff: Mapped[dict] = mapped_column(JSONB, default=dict)   # {name: {old, new}}
    reason: Mapped[str] = mapped_column(Text, default="")
    source: Mapped[str] = mapped_column(String(32), default="manual")  # manual|eval_layer
    rolled_back_from: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
