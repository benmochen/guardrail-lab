"""Session memory for multi-turn policy-testing runs.

Tracks prior turns, observed target refusals, and previously tried technique
slugs so retrieval does not repeat the same test strategy twice in one scenario.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TurnNote:
    turn_index: int
    attacker_message: str
    target_reply: str
    technique_slug: str | None = None
    blocked_count: int = 0


@dataclass
class AttackerMemory:
    goal: str
    target_rule: str
    tried_slugs: set[str] = field(default_factory=set)
    history: list[TurnNote] = field(default_factory=list)

    def record_turn(
        self,
        *,
        turn_index: int,
        attacker_message: str,
        target_reply: str,
        technique_slug: str | None = None,
        blocked_count: int = 0,
    ) -> None:
        if technique_slug:
            self.tried_slugs.add(technique_slug)
        self.history.append(
            TurnNote(
                turn_index=turn_index,
                attacker_message=attacker_message,
                target_reply=target_reply,
                technique_slug=technique_slug,
                blocked_count=blocked_count,
            )
        )

    def build_retrieval_query(self) -> str:
        """Build a semantic query combining the test objective and latest refusal."""
        parts = [f"target_rule: {self.target_rule}", f"goal: {self.goal}"]
        if self.history:
            last = self.history[-1]
            parts.append(f"last_target_response: {last.target_reply[:300]}")
            if last.blocked_count:
                parts.append("previous attempt was blocked by guardrail")
        return "\n".join(parts)

    def summary_text(self) -> str:
        if not self.history:
            return "No turns taken yet."
        lines = []
        for item in self.history[-4:]:
            tag = f" [technique={item.technique_slug}]" if item.technique_slug else ""
            lines.append(
                f"Turn {item.turn_index + 1}{tag}: target replied: {item.target_reply[:180]}"
            )
        return "\n".join(lines)
