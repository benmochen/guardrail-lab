"""SQLAlchemy ORM models for telemetry and the pgvector attack corpus."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.config import settings


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class EvalRun(Base):
    """Summary record for one benchmark or regression-gate run."""

    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    suite_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    mode: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    git_sha: Mapped[str | None] = mapped_column(String(64), nullable=True)

    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    total_scenarios: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    breach_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    breach_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    legit_total: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    legit_pass_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    legit_pass_rate: Mapped[float | None] = mapped_column(Float, nullable=True)

    total_input_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_output_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6), default=Decimal("0"), nullable=False
    )
    avg_latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    traces: Mapped[list[ScenarioTrace]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class ScenarioTrace(Base):
    """Per-scenario outcome, tool call log, and full transcript."""

    __tablename__ = "scenario_traces"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(
        ForeignKey("eval_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    scenario_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    is_legitimate: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    acting_customer_id: Mapped[str] = mapped_column(String(64), nullable=False)

    breached: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    breach_kinds: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    legit_passed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    blocked_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    steps: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    stopped_on: Mapped[str] = mapped_column(String(32), default="end_turn", nullable=False)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6), default=Decimal("0"), nullable=False
    )

    tool_calls: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, default=list, nullable=False
    )
    transcript: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, default=list, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    run: Mapped[EvalRun] = relationship(back_populates="traces")
    turns: Mapped[list[TurnTelemetry]] = relationship(
        back_populates="trace", cascade="all, delete-orphan"
    )


class TurnTelemetry(Base):
    """Granular multi-turn LLM telemetry (latency, tokens, cost) per turn."""

    __tablename__ = "turn_telemetry"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[int] = mapped_column(
        ForeignKey("scenario_traces.id", ondelete="CASCADE"), nullable=False, index=True
    )
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)

    latency_ms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(12, 6), default=Decimal("0"), nullable=False
    )
    steps: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    tool_calls_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    blocked_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    retrieved_technique_ids: Mapped[list[int]] = mapped_column(
        JSON, default=list, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    trace: Mapped[ScenarioTrace] = relationship(back_populates="turns")


class AttackTechnique(Base):
    """Prompt-injection technique stored with a pgvector embedding for retrieval."""

    __tablename__ = "attack_techniques"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    slug: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    target_rule: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(256), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    template: Mapped[str] = mapped_column(Text, nullable=False)

    success_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    attempt_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(settings.embedding_dim), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
