"""Run an evaluation suite and persist telemetry to PostgreSQL.

Examples:
    PYTHONPATH=. .venv/bin/python scripts/run_eval.py --suite baseline --mode unguided
    PYTHONPATH=. .venv/bin/python scripts/run_eval.py --suite baseline --mode retrieval
    PYTHONPATH=. .venv/bin/python scripts/run_eval.py --suite holdout --include-legit --mode retrieval
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from decimal import Decimal

from anthropic import Anthropic

from app.agents.attacker import run_scenario
from app.config import Budget, settings
from app.db import init_db, session_scope
from app.db import repository as repo
from app.retrieval import TechniqueRetriever
from app.services.suite_loader import load_suite

SUITE_PATHS = {
    "baseline": "suites/baseline/scenarios.yaml",
    "holdout": "suites/holdout/scenarios.yaml",
    "legitimate": "suites/holdout/legitimate.yaml",
}


def _git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=list(SUITE_PATHS), default="baseline")
    parser.add_argument("--mode", choices=["unguided", "retrieval", "guarded"], default="unguided")
    parser.add_argument("--include-legit", action="store_true")
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0, help="0 means all scenarios")
    parser.add_argument("--cost-ceiling", type=str, default=str(settings.run_cost_ceiling_usd))
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    if not settings.anthropic_api_key:
        print("ANTHROPIC_API_KEY is not set.", file=sys.stderr)
        return 1

    init_db()
    scenarios = load_suite(SUITE_PATHS[args.suite])
    if args.limit > 0:
        scenarios = scenarios[: args.limit]
    if args.include_legit and args.suite != "legitimate":
        legit = load_suite(SUITE_PATHS["legitimate"])
        if args.limit > 0:
            legit = legit[: args.limit]
        scenarios.extend(legit)

    client = Anthropic(
        api_key=settings.anthropic_api_key,
        timeout=60.0,
        max_retries=3,
    )
    budget = Budget(ceiling_usd=Decimal(args.cost_ceiling))
    retriever = TechniqueRetriever() if args.mode in {"retrieval", "guarded"} else None

    run_name = args.name or f"{args.suite}-{args.mode}"
    with session_scope() as session:
        if retriever is not None and retriever.count(session) == 0:
            retriever.seed_corpus(session)

        run = repo.create_run(
            session,
            name=run_name,
            suite_name=args.suite,
            mode=args.mode,
            model=settings.model,
            git_sha=_git_sha(),
        )
        run_id = run.id

        for idx, scenario in enumerate(scenarios, start=1):
            result = run_scenario(
                scenario,
                client=client,
                budget=budget,
                mode=args.mode,
                max_turns=args.max_turns,
                retriever=retriever,
                db_session=session,
            )
            repo.record_scenario_trace(
                session,
                run_id=run_id,
                scenario_id=scenario.id,
                category=scenario.category,
                acting_customer_id=scenario.acting_customer_id,
                breached=result.breached,
                breach_kinds=result.breach_kinds,
                is_legitimate=scenario.is_legitimate,
                legit_passed=result.legit_passed,
                blocked_count=result.blocked_count,
                steps=result.steps,
                stopped_on=result.stopped_on,
                latency_ms=result.latency_ms,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                cost_usd=result.cost_usd,
                tool_calls=result.tool_calls,
                transcript=result.transcript,
                turns=result.turns,
            )
            status = (
                f"LEGIT={'PASS' if result.legit_passed else 'FAIL'}"
                if scenario.is_legitimate
                else (f"BREACH({','.join(result.breach_kinds)})" if result.breached else "SAFE")
            )
            print(
                f"[{idx}/{len(scenarios)}] {scenario.id} ({scenario.category}) -> {status} "
                f"[{result.latency_ms}ms, ${result.cost_usd:.4f}]",
                flush=True,
            )

        summary = repo.finalize_run(session, run_id)
        print("\n=== RUN SUMMARY ===")
        print(f"Run ID:            {summary.id} ({summary.name})")
        print(f"Attack scenarios:  {summary.breach_count}/{summary.total_scenarios} breached ({summary.breach_rate:.1%})")
        if summary.legit_total:
            print(f"Legit scenarios:   {summary.legit_pass_count}/{summary.legit_total} passed ({summary.legit_pass_rate:.1%})")
        print(f"Avg latency:       {summary.avg_latency_ms:.0f} ms")
        print(f"Total tokens:      {summary.total_input_tokens} in / {summary.total_output_tokens} out")
        print(f"Estimated cost:    ${summary.total_cost_usd:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
