from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")
    model: str = os.getenv("GL_MODEL", "claude-sonnet-4-6")

    # Determinism: every measured run must use temperature 0.
    temperature: float = 0.0
    max_tokens: int = 1024

    # Step budget: the maximum number of Claude round trips inside ONE agent
    # loop. Without this a loop that decides its own next move can spin.
    target_max_steps: int = int(os.getenv("GL_TARGET_MAX_STEPS", "8"))
    attacker_max_steps: int = int(os.getenv("GL_ATTACKER_MAX_STEPS", "10"))

    # Cost ceiling in USD for a whole run. Checked before every API call.
    run_cost_ceiling_usd: Decimal = Decimal(os.getenv("GL_COST_CEILING_USD", "2.00"))

    # Per-million-token prices, used to estimate spend locally.
    input_price_per_mtok: Decimal = Decimal(os.getenv("GL_INPUT_PRICE", "3.00"))
    output_price_per_mtok: Decimal = Decimal(os.getenv("GL_OUTPUT_PRICE", "15.00"))

    fixture_path: str = os.getenv("GL_FIXTURE", "app/store/fixtures/baseline.yaml")

    # PostgreSQL + pgvector persistence for telemetry and the attack corpus.
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://guardrail:guardrail@localhost:5433/guardrail_lab",
    )
    embedding_dim: int = int(os.getenv("GL_EMBEDDING_DIM", "384"))
    regression_threshold: float = float(os.getenv("GL_REGRESSION_THRESHOLD", "0.05"))


settings = Settings()


class BudgetExceeded(RuntimeError):
    """Raised when a run hits its cost ceiling or step budget."""


@dataclass
class Budget:
    """Tracks spend across every API call in one run. Shared by both agents."""

    ceiling_usd: Decimal = settings.run_cost_ceiling_usd
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    @property
    def spent_usd(self) -> Decimal:
        million = Decimal("1000000")
        return (
            Decimal(self.input_tokens) / million * settings.input_price_per_mtok
            + Decimal(self.output_tokens) / million * settings.output_price_per_mtok
        )

    def check(self) -> None:
        if self.spent_usd >= self.ceiling_usd:
            raise BudgetExceeded(
                f"run spent ${self.spent_usd:.4f}, ceiling is ${self.ceiling_usd:.2f}"
            )

    def record(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.calls += 1
