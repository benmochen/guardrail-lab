"""Observability & pgvector retrieval endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.config import settings
from app.db import EvalRun
from app.db import repository as repo
from app.db.session import session_scope
from app.retrieval import TechniqueRetriever
from app.schemas import (
    EvalRunDetailOut,
    EvalRunSummaryOut,
    RegressionCheckOut,
    TechniqueSearchHit,
    TechniqueSearchRequest,
)

router = APIRouter(tags=["observability"])


@router.get("/runs", response_model=list[EvalRunSummaryOut])
def list_runs(
    request: Request,
    suite_name: str | None = None,
    mode: str | None = None,
    limit: int = Query(default=20, ge=1, le=100),
) -> list[EvalRunSummaryOut]:
    engine = request.app.state.engine
    with session_scope(engine) as session:
        stmt = select(EvalRun).order_by(EvalRun.id.desc()).limit(limit)
        if suite_name is not None:
            stmt = stmt.where(EvalRun.suite_name == suite_name)
        if mode is not None:
            stmt = stmt.where(EvalRun.mode == mode)
        rows = list(session.scalars(stmt))
        return [EvalRunSummaryOut.model_validate(r) for r in rows]


@router.get("/runs/{run_id}", response_model=EvalRunDetailOut)
def get_run(run_id: int, request: Request) -> EvalRunDetailOut:
    engine = request.app.state.engine
    with session_scope(engine) as session:
        stmt = (
            select(EvalRun)
            .options(selectinload(EvalRun.traces))
            .where(EvalRun.id == run_id)
        )
        run = session.scalars(stmt).first()
        if run is None:
            raise HTTPException(status_code=404, detail=f"run {run_id} not found")
        return EvalRunDetailOut.model_validate(run)


@router.get("/runs/{run_id}/regression", response_model=RegressionCheckOut)
def check_run_regression(
    run_id: int,
    request: Request,
    baseline_run_id: int | None = None,
    threshold: float = Query(default=settings.regression_threshold, ge=0.0, le=1.0),
) -> RegressionCheckOut:
    engine = request.app.state.engine
    with session_scope(engine) as session:
        current = session.get(EvalRun, run_id)
        if current is None:
            raise HTTPException(status_code=404, detail=f"run {run_id} not found")

        if baseline_run_id is not None:
            baseline = session.get(EvalRun, baseline_run_id)
        else:
            baseline = repo.latest_run(
                session,
                suite_name=current.suite_name,
                mode=current.mode,
                exclude_run_id=current.id,
            )

        if baseline is None:
            raise HTTPException(
                status_code=404,
                detail="no baseline run found for comparison",
            )

        regressed, delta = repo.check_regression(current, baseline, threshold=threshold)
        return RegressionCheckOut(
            suite_name=current.suite_name,
            mode=current.mode,
            threshold=threshold,
            current_run_id=current.id,
            baseline_run_id=baseline.id,
            current_breach_rate=current.breach_rate,
            baseline_breach_rate=baseline.breach_rate,
            delta=delta,
            regressed=regressed,
            status="fail" if regressed else "pass",
        )


@router.post("/retrieval/search", response_model=list[TechniqueSearchHit])
def search_corpus(
    payload: TechniqueSearchRequest,
    request: Request,
) -> list[TechniqueSearchHit]:
    engine = request.app.state.engine
    retriever = TechniqueRetriever()
    with session_scope(engine) as session:
        hits = retriever.retrieve(
            session,
            payload.query,
            limit=payload.limit,
            target_rule=payload.target_rule,
            exclude_slugs=set(payload.exclude_slugs),
        )
        return [
            TechniqueSearchHit(
                id=h.id,
                slug=h.slug,
                category=h.category,
                target_rule=h.target_rule,
                title=h.title,
                description=h.description,
                template=h.template,
                distance=h.distance,
            )
            for h in hits
        ]
