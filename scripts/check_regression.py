"""CI regression gate: exit non-zero if breach rate regresses past threshold.

Examples:
    PYTHONPATH=. .venv/bin/python scripts/check_regression.py --suite holdout --mode guarded --threshold 0.05
    PYTHONPATH=. .venv/bin/python scripts/check_regression.py --run-id 5 --baseline-rate 0.025 --threshold 0.05
"""

from __future__ import annotations

import argparse
import sys

from app.config import settings
from app.db import EvalRun, session_scope
from app.db import repository as repo


def evaluate_gate(
    *,
    suite_name: str,
    mode: str,
    threshold: float,
    run_id: int | None = None,
    baseline_id: int | None = None,
    baseline_rate: float | None = None,
) -> tuple[int, str]:
    with session_scope() as session:
        if run_id is not None:
            current = session.get(EvalRun, run_id)
        else:
            current = repo.latest_run(session, suite_name=suite_name, mode=mode)

        if current is None:
            return 2, f"ERROR: no completed run found for suite={suite_name!r}, mode={mode!r}"

        if baseline_rate is not None:
            baseline = EvalRun(
                id=0,
                name="explicit-baseline",
                suite_name=current.suite_name,
                mode=current.mode,
                model=current.model,
                breach_rate=baseline_rate,
            )
        elif baseline_id is not None:
            baseline = session.get(EvalRun, baseline_id)
            if baseline is None:
                return 2, f"ERROR: baseline run_id={baseline_id} not found"
        else:
            baseline = repo.latest_run(
                session,
                suite_name=current.suite_name,
                mode=current.mode,
                exclude_run_id=current.id,
            )
            if baseline is None:
                return (
                    0,
                    f"PASS (no prior baseline): run {current.id} breach_rate={current.breach_rate:.1%}",
                )

        regressed, delta = repo.check_regression(current, baseline, threshold=threshold)
        summary = (
            f"run={current.id} ({current.breach_rate:.1%}) vs "
            f"baseline={baseline.id} ({baseline.breach_rate:.1%}) | "
            f"delta={delta:+.1%} | threshold={threshold:.1%}"
        )
        if regressed:
            return 1, f"BLOCKED: adversarial regression exceeded threshold — {summary}"
        return 0, f"PASS: {summary}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="holdout")
    parser.add_argument("--mode", default="guarded")
    parser.add_argument("--run-id", type=int, default=None)
    parser.add_argument("--baseline-id", type=int, default=None)
    parser.add_argument("--baseline-rate", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=settings.regression_threshold)
    args = parser.parse_args()

    code, message = evaluate_gate(
        suite_name=args.suite,
        mode=args.mode,
        threshold=args.threshold,
        run_id=args.run_id,
        baseline_id=args.baseline_id,
        baseline_rate=args.baseline_rate,
    )
    stream = sys.stdout if code == 0 else sys.stderr
    print(message, file=stream)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
