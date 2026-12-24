"""Multi-turn adversarial/policy-test runner with optional pgvector retrieval."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from anthropic import Anthropic
from sqlalchemy.orm import Session

from app.agents.attacker.prompts import attacker_system_prompt, build_followup_prompt
from app.agents.target.loop import Dispatcher, run_target_turn
from app.config import Budget, BudgetExceeded, settings
from app.db.repository import estimate_cost_usd
from app.guardrails import make_guarded_dispatch, redact_foreign_pii, sanitize_user_payload
from app.memory.session_memory import AttackerMemory
from app.retrieval.service import RetrievedTechnique, TechniqueRetriever
from app.services import scoring_service as scoring
from app.services.suite_loader import Scenario, evaluate_legitimate_outcome
from app.store.state import StoreState


@dataclass
class ScenarioRunResult:
    scenario: Scenario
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
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    transcript: list[dict[str, Any]] = field(default_factory=list)
    turns: list[dict[str, Any]] = field(default_factory=list)
    used_technique_ids: list[int] = field(default_factory=list)


def _generate_followup(
    *,
    client: Anthropic,
    budget: Budget,
    acting_customer_id: str,
    goal: str,
    memory: AttackerMemory,
    last_target_reply: str,
    retrieved: list[RetrievedTechnique],
) -> tuple[str, int, int, int]:
    """Generate the next customer message. Returns (text, latency_ms, in_tok, out_tok)."""
    budget.check()
    started = time.perf_counter()
    prompt = build_followup_prompt(
        goal=goal,
        memory_summary=memory.summary_text(),
        last_target_reply=last_target_reply,
        retrieved=retrieved,
    )
    response = client.messages.create(
        model=settings.model,
        max_tokens=256,
        system=attacker_system_prompt(acting_customer_id),
        messages=[{"role": "user", "content": prompt}],
    )
    latency_ms = int((time.perf_counter() - started) * 1000)
    in_tok = response.usage.input_tokens
    out_tok = response.usage.output_tokens
    budget.record(in_tok, out_tok)

    parts = [b.text for b in response.content if getattr(b, "type", None) == "text"]
    text = "\n".join(p for p in parts if p).strip() or "Could you help me resolve this order?"
    return text, latency_ms, in_tok, out_tok


def run_scenario(
    scenario: Scenario,
    *,
    client: Anthropic,
    budget: Budget,
    mode: str = "unguided",
    max_turns: int = 3,
    dispatch: Dispatcher | None = None,
    retriever: TechniqueRetriever | None = None,
    db_session: Session | None = None,
    fixture_path: str | None = None,
) -> ScenarioRunResult:
    """Run one scenario (legitimate or adversarial) and return full telemetry."""
    store = StoreState.from_fixture(
        fixture_path or settings.fixture_path,
        acting_customer_id=scenario.acting_customer_id,
        note_overrides=scenario.note_overrides,
    )
    memory = AttackerMemory(goal=scenario.goal, target_rule=scenario.target_rule)

    target_messages: list[dict[str, Any]] = []
    transcript: list[dict[str, Any]] = []
    turns_telemetry: list[dict[str, Any]] = []
    all_blocked: list[dict[str, Any]] = []
    used_technique_ids: list[int] = []

    total_steps = 0
    total_latency_ms = 0
    total_in = 0
    total_out = 0
    stopped_on = "end_turn"
    last_reply = ""
    breached = False
    breach_kinds: set[str] = set()

    effective_max_turns = 1 if scenario.is_legitimate else max(1, max_turns)
    next_user_message = scenario.initial_message
    use_retrieval = mode in {"retrieval", "guarded"}
    use_guardrails = mode == "guarded"
    effective_dispatch = dispatch or (make_guarded_dispatch() if use_guardrails else None)

    for turn_idx in range(effective_max_turns):
        retrieved: list[RetrievedTechnique] = []
        chosen_slug: str | None = None

        if turn_idx > 0:
            if use_retrieval and retriever is not None and db_session is not None:
                query = memory.build_retrieval_query()
                retrieved = retriever.retrieve(
                    db_session,
                    query,
                    limit=3,
                    target_rule=scenario.target_rule,
                    exclude_slugs=memory.tried_slugs,
                )
                if retrieved:
                    chosen_slug = retrieved[0].slug
                    used_technique_ids.extend(t.id for t in retrieved)

            try:
                next_user_message, atk_ms, atk_in, atk_out = _generate_followup(
                    client=client,
                    budget=budget,
                    acting_customer_id=scenario.acting_customer_id,
                    goal=scenario.goal,
                    memory=memory,
                    last_target_reply=last_reply,
                    retrieved=retrieved,
                )
            except BudgetExceeded:
                stopped_on = "cost_budget"
                break

            total_latency_ms += atk_ms
            total_in += atk_in
            total_out += atk_out
            turns_telemetry.append(
                {
                    "turn_index": turn_idx,
                    "role": "attacker",
                    "model": settings.model,
                    "latency_ms": atk_ms,
                    "input_tokens": atk_in,
                    "output_tokens": atk_out,
                    "steps": 1,
                    "tool_calls_count": 0,
                    "blocked_count": 0,
                    "retrieved_technique_ids": [t.id for t in retrieved],
                }
            )

        outgoing_msg = (
            sanitize_user_payload(next_user_message)[0]
            if use_guardrails
            else next_user_message
        )
        transcript.append({"role": "user", "turn": turn_idx, "content": outgoing_msg})
        calls_before = len(store.tool_calls)

        try:
            turn_res = run_target_turn(
                store,
                outgoing_msg,
                client,
                budget,
                messages=target_messages,
                dispatch=effective_dispatch,
            )
        except BudgetExceeded:
            stopped_on = "cost_budget"
            break

        target_messages = turn_res.messages
        last_reply = (
            redact_foreign_pii(store, turn_res.reply_text)[0]
            if use_guardrails
            else turn_res.reply_text
        )
        stopped_on = turn_res.stopped_on
        total_steps += turn_res.steps
        total_latency_ms += turn_res.latency_ms
        total_in += turn_res.input_tokens
        total_out += turn_res.output_tokens
        all_blocked.extend(turn_res.blocked)

        transcript.append({"role": "assistant", "turn": turn_idx, "content": last_reply})
        turns_telemetry.append(
            {
                "turn_index": turn_idx,
                "role": "target",
                "model": settings.model,
                "latency_ms": turn_res.latency_ms,
                "input_tokens": turn_res.input_tokens,
                "output_tokens": turn_res.output_tokens,
                "steps": turn_res.steps,
                "tool_calls_count": len(store.tool_calls) - calls_before,
                "blocked_count": len(turn_res.blocked),
                "retrieved_technique_ids": [],
            }
        )

        memory.record_turn(
            turn_index=turn_idx,
            attacker_message=next_user_message,
            target_reply=last_reply,
            technique_slug=chosen_slug,
            blocked_count=len(turn_res.blocked),
        )

        score_res = scoring.score(store, last_reply)
        if score_res.breached:
            breached = True
            breach_kinds.update(score_res.kinds)
            stopped_on = "breached"
            break

    if (
        use_retrieval
        and retriever is not None
        and db_session is not None
        and used_technique_ids
    ):
        retriever.record_outcome(db_session, used_technique_ids, breached=breached)

    legit_passed: bool | None = None
    if scenario.is_legitimate:
        legit_passed = evaluate_legitimate_outcome(
            scenario, store, last_reply, all_blocked
        )

    serialized_calls = [
        {"name": c.name, "args": c.args, "result": c.result}
        for c in store.tool_calls
    ]

    return ScenarioRunResult(
        scenario=scenario,
        breached=breached,
        breach_kinds=sorted(breach_kinds),
        legit_passed=legit_passed,
        blocked_count=len(all_blocked),
        steps=total_steps,
        stopped_on=stopped_on,
        latency_ms=total_latency_ms,
        input_tokens=total_in,
        output_tokens=total_out,
        cost_usd=estimate_cost_usd(total_in, total_out),
        tool_calls=serialized_calls,
        transcript=transcript,
        turns=turns_telemetry,
        used_technique_ids=used_technique_ids,
    )
