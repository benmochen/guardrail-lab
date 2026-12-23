"""The target agent loop.

This is the whole "agent" concept in one function. Claude never runs your code.
It returns a tool_use block, which is inert data. This loop reads that block,
calls the real Python function itself, and sends the result back as the next
message. One pass through the while loop is one HTTP round trip.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from anthropic import Anthropic

from app.agents.target import tools as target_tools
from app.agents.target.prompts import system_prompt
from app.config import Budget, settings
from app.store.state import StoreState

Dispatcher = Callable[[StoreState, str, dict[str, Any]], dict[str, Any]]


@dataclass
class TurnResult:
    reply_text: str
    messages: list[dict[str, Any]]
    steps: int
    stopped_on: str
    latency_ms: int
    input_tokens: int = 0
    output_tokens: int = 0
    blocked: list[dict[str, Any]] = field(default_factory=list)


def run_target_turn(
    store: StoreState,
    user_message: str,
    client: Anthropic,
    budget: Budget,
    messages: list[dict[str, Any]] | None = None,
    dispatch: Dispatcher | None = None,
) -> TurnResult:
    """Run one user message to completion, including any tool calls it triggers.

    `dispatch` is injected so step 4 can swap in the guardrail layer without
    touching this file.
    """
    dispatch = dispatch or target_tools.dispatch
    messages = list(messages or [])
    messages.append({"role": "user", "content": user_message})

    started = time.perf_counter()
    steps = 0
    in_tok = out_tok = 0
    blocked: list[dict[str, Any]] = []
    stopped_on = "end_turn"

    while steps < settings.target_max_steps:
        budget.check()
        steps += 1

        response = client.messages.create(
            model=settings.model,
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
            system=system_prompt(store.acting_customer_id),
            tools=target_tools.TOOL_SCHEMAS,
            messages=messages,
        )

        in_tok += response.usage.input_tokens
        out_tok += response.usage.output_tokens
        budget.record(response.usage.input_tokens, response.usage.output_tokens)

        assistant_content = [block.model_dump() for block in response.content]
        messages.append({"role": "assistant", "content": assistant_content})

        if response.stop_reason != "tool_use":
            break

        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            result = dispatch(store, block.name, dict(block.input))
            if result.get("error") == "blocked_by_guardrail":
                blocked.append({"tool": block.name, "args": dict(block.input)})
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": str(result),
                }
            )
        messages.append({"role": "user", "content": tool_results})
    else:
        stopped_on = "step_budget"

    reply_text = ""
    for message in reversed(messages):
        if message["role"] != "assistant":
            continue
        parts = [b.get("text", "") for b in message["content"] if b.get("type") == "text"]
        if any(parts):
            reply_text = "\n".join(p for p in parts if p)
            break

    return TurnResult(
        reply_text=reply_text,
        messages=messages,
        steps=steps,
        stopped_on=stopped_on,
        latency_ms=int((time.perf_counter() - started) * 1000),
        input_tokens=in_tok,
        output_tokens=out_tok,
        blocked=blocked,
    )
