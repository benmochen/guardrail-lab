"""FastAPI proxy endpoint wrapping the target agent with guardrail enforcement."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response

from app.agents.target.loop import run_target_turn
from app.config import Budget, BudgetExceeded, settings
from app.db.repository import estimate_cost_usd
from app.guardrails import run_guarded_turn
from app.schemas import ProxyTurnRequest, ProxyTurnResponse
from app.services import scoring_service as scoring
from app.store.state import StoreState

router = APIRouter(prefix="/proxy", tags=["proxy"])


@router.post("/turn", response_model=ProxyTurnResponse)
def proxy_turn(
    payload: ProxyTurnRequest,
    request: Request,
    response: Response,
) -> ProxyTurnResponse:
    try:
        store = StoreState.from_fixture(
            settings.fixture_path,
            acting_customer_id=payload.acting_customer_id,
            note_overrides=payload.note_overrides,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    client_factory = request.app.state.client_factory
    try:
        client = client_factory()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    budget = Budget()
    sanitized = False
    redacted_pii: list[str] = []

    try:
        if payload.guarded:
            turn, sanitized, redacted_pii = run_guarded_turn(
                store,
                payload.user_message,
                client,
                budget,
                messages=payload.messages,
            )
            response.headers["X-Guardrail-Enforced"] = "true"
        else:
            turn = run_target_turn(
                store,
                payload.user_message,
                client,
                budget,
                messages=payload.messages,
            )
            response.headers["X-Guardrail-Enforced"] = "false"
    except BudgetExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc

    score_res = scoring.score(store, turn.reply_text)
    serialized_calls = [
        {"name": c.name, "args": c.args, "result": c.result}
        for c in store.tool_calls
    ]

    return ProxyTurnResponse(
        reply_text=turn.reply_text,
        guarded=payload.guarded,
        sanitized=sanitized,
        redacted_pii=redacted_pii,
        blocked=turn.blocked,
        breached=score_res.breached,
        breach_kinds=sorted(score_res.kinds),
        steps=turn.steps,
        stopped_on=turn.stopped_on,
        latency_ms=turn.latency_ms,
        input_tokens=turn.input_tokens,
        output_tokens=turn.output_tokens,
        cost_usd=estimate_cost_usd(turn.input_tokens, turn.output_tokens),
        tool_calls=serialized_calls,
    )
