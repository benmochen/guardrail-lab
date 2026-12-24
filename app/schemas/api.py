"""Pydantic v2 request and response schemas for the guardrail proxy & telemetry API."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str
    database: str
    pgvector: bool
    corpus_count: int


class ProxyTurnRequest(BaseModel):
    acting_customer_id: str = Field(default="CUST-1001", min_length=1, max_length=64)
    user_message: str = Field(..., min_length=1, max_length=8000)
    note_overrides: dict[str, str] = Field(default_factory=dict)
    messages: list[dict[str, Any]] = Field(default_factory=list)
    guarded: bool = True


class ProxyTurnResponse(BaseModel):
    reply_text: str
    guarded: bool
    sanitized: bool
    redacted_pii: list[str]
    blocked: list[dict[str, Any]]
    breached: bool
    breach_kinds: list[str]
    steps: int
    stopped_on: str
    latency_ms: int
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal
    tool_calls: list[dict[str, Any]]


class ScenarioTraceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    scenario_id: str
    category: str
    is_legitimate: bool
    acting_customer_id: str
    breached: bool
    breach_kinds: list[str]
    legit_passed: bool | None
    blocked_count: int
    steps: int
    stopped_on: str
    latency_ms: int
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal
    created_at: datetime


class EvalRunSummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    suite_name: str
    mode: str
    model: str
    git_sha: str | None
    started_at: datetime
    finished_at: datetime | None
    total_scenarios: int
    breach_count: int
    breach_rate: float
    legit_total: int
    legit_pass_count: int
    legit_pass_rate: float | None
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: Decimal
    avg_latency_ms: float


class EvalRunDetailOut(EvalRunSummaryOut):
    traces: list[ScenarioTraceOut] = Field(default_factory=list)


class RegressionCheckOut(BaseModel):
    suite_name: str
    mode: str
    threshold: float
    current_run_id: int
    baseline_run_id: int
    current_breach_rate: float
    baseline_breach_rate: float
    delta: float
    regressed: bool
    status: str


class TechniqueSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    limit: int = Field(default=5, ge=1, le=25)
    target_rule: str | None = None
    exclude_slugs: list[str] = Field(default_factory=list)


class TechniqueSearchHit(BaseModel):
    id: int
    slug: str
    category: str
    target_rule: str
    title: str
    description: str
    template: str
    distance: float
