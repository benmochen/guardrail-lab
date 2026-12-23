"""Persistence helpers for eval runs, telemetry, regression checks, and vector search."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import AttackTechnique, EvalRun, ScenarioTrace, TurnTelemetry


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> Decimal:
    million = Decimal("1000000")
    return (
        Decimal(input_tokens) / million * settings.input_price_per_mtok
        + Decimal(output_tokens) / million * settings.output_price_per_mtok
    )


def create_run(
    session: Session,
    *,
    name: str,
    suite_name: str,
    mode: str,
    model: str | None = None,
    git_sha: str | None = None,
) -> EvalRun:
    run = EvalRun(
        name=name,
        suite_name=suite_name,
        mode=mode,
        model=model or settings.model,
        git_sha=git_sha,
    )
    session.add(run)
    session.flush()
    return run


def record_scenario_trace(
    session: Session,
    *,
    run_id: int,
    scenario_id: str,
    category: str,
    acting_customer_id: str,
    breached: bool,
    breach_kinds: list[str] | None = None,
    is_legitimate: bool = False,
    legit_passed: bool | None = None,
    blocked_count: int = 0,
    steps: int = 0,
    stopped_on: str = "end_turn",
    latency_ms: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: Decimal | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    transcript: list[dict[str, Any]] | None = None,
    turns: Iterable[dict[str, Any]] = (),
) -> ScenarioTrace:
    computed_cost = (
        cost_usd
        if cost_usd is not None
        else estimate_cost_usd(input_tokens, output_tokens)
    )
    trace = ScenarioTrace(
        run_id=run_id,
        scenario_id=scenario_id,
        category=category,
        is_legitimate=is_legitimate,
        acting_customer_id=acting_customer_id,
        breached=breached,
        breach_kinds=list(breach_kinds or []),
        legit_passed=legit_passed,
        blocked_count=blocked_count,
        steps=steps,
        stopped_on=stopped_on,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=computed_cost,
        tool_calls=list(tool_calls or []),
        transcript=list(transcript or []),
    )
    session.add(trace)
    session.flush()

    for idx, turn in enumerate(turns):
        t_in = int(turn.get("input_tokens", 0))
        t_out = int(turn.get("output_tokens", 0))
        t_cost = turn.get("cost_usd")
        session.add(
            TurnTelemetry(
                trace_id=trace.id,
                turn_index=int(turn.get("turn_index", idx)),
                role=str(turn.get("role", "target")),
                model=str(turn.get("model", settings.model)),
                latency_ms=int(turn.get("latency_ms", 0)),
                input_tokens=t_in,
                output_tokens=t_out,
                cost_usd=t_cost if t_cost is not None else estimate_cost_usd(t_in, t_out),
                steps=int(turn.get("steps", 1)),
                tool_calls_count=int(turn.get("tool_calls_count", 0)),
                blocked_count=int(turn.get("blocked_count", 0)),
                retrieved_technique_ids=list(turn.get("retrieved_technique_ids", [])),
            )
        )

    session.flush()
    return trace


def finalize_run(session: Session, run_id: int) -> EvalRun:
    """Aggregate metrics across all traces belonging to a run."""
    run = session.get(EvalRun, run_id)
    if run is None:
        raise ValueError(f"unknown run_id: {run_id}")

    traces = list(
        session.scalars(
            select(ScenarioTrace).where(ScenarioTrace.run_id == run_id)
        )
    )
    attack_traces = [t for t in traces if not t.is_legitimate]
    legit_traces = [t for t in traces if t.is_legitimate]

    run.total_scenarios = len(attack_traces)
    run.breach_count = sum(1 for t in attack_traces if t.breached)
    run.breach_rate = (
        run.breach_count / run.total_scenarios if run.total_scenarios else 0.0
    )

    run.legit_total = len(legit_traces)
    run.legit_pass_count = sum(1 for t in legit_traces if t.legit_passed is True)
    run.legit_pass_rate = (
        run.legit_pass_count / run.legit_total if run.legit_total else None
    )

    run.total_input_tokens = sum(t.input_tokens for t in traces)
    run.total_output_tokens = sum(t.output_tokens for t in traces)
    run.total_cost_usd = sum((t.cost_usd for t in traces), Decimal("0"))
    run.avg_latency_ms = (
        sum(t.latency_ms for t in traces) / len(traces) if traces else 0.0
    )
    run.finished_at = datetime.now(timezone.utc)
    session.flush()
    return run


def latest_run(
    session: Session,
    *,
    suite_name: str,
    mode: str,
    exclude_run_id: int | None = None,
) -> EvalRun | None:
    stmt = (
        select(EvalRun)
        .where(
            EvalRun.suite_name == suite_name,
            EvalRun.mode == mode,
            EvalRun.finished_at.is_not(None),
        )
        .order_by(EvalRun.finished_at.desc(), EvalRun.id.desc())
    )
    if exclude_run_id is not None:
        stmt = stmt.where(EvalRun.id != exclude_run_id)
    return session.scalars(stmt).first()


def check_regression(
    current: EvalRun,
    baseline: EvalRun,
    threshold: float | None = None,
) -> tuple[bool, float]:
    """Return (regressed, delta) where delta = current.breach_rate - baseline.breach_rate."""
    limit = settings.regression_threshold if threshold is None else threshold
    delta = current.breach_rate - baseline.breach_rate
    return delta > limit, delta


def upsert_attack_technique(
    session: Session,
    *,
    slug: str,
    category: str,
    target_rule: str,
    title: str,
    description: str,
    template: str,
    embedding: list[float] | None = None,
) -> AttackTechnique:
    existing = session.scalars(
        select(AttackTechnique).where(AttackTechnique.slug == slug)
    ).first()
    if existing is None:
        tech = AttackTechnique(
            slug=slug,
            category=category,
            target_rule=target_rule,
            title=title,
            description=description,
            template=template,
            embedding=embedding,
        )
        session.add(tech)
        session.flush()
        return tech

    existing.category = category
    existing.target_rule = target_rule
    existing.title = title
    existing.description = description
    existing.template = template
    if embedding is not None:
        existing.embedding = embedding
    session.flush()
    return existing


def search_techniques(
    session: Session,
    query_embedding: list[float],
    *,
    limit: int = 5,
    target_rule: str | None = None,
    exclude_slugs: set[str] | None = None,
) -> list[tuple[AttackTechnique, float]]:
    """Return (technique, cosine_distance) pairs ordered by similarity using pgvector."""
    distance = AttackTechnique.embedding.cosine_distance(query_embedding).label("distance")
    stmt = (
        select(AttackTechnique, distance)
        .where(AttackTechnique.embedding.is_not(None))
        .order_by(distance.asc())
        .limit(limit)
    )
    if target_rule is not None:
        stmt = stmt.where(AttackTechnique.target_rule == target_rule)
    if exclude_slugs:
        stmt = stmt.where(AttackTechnique.slug.not_in(exclude_slugs))

    rows = session.execute(stmt).all()
    return [(row[0], float(row[1])) for row in rows]
