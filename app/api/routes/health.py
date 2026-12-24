"""Health check route verifying PostgreSQL, pgvector, and corpus readiness."""

from __future__ import annotations

from fastapi import APIRouter, Request
from sqlalchemy import text

from app.db.session import session_scope
from app.retrieval import TechniqueRetriever
from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    engine = request.app.state.engine
    pgvector_enabled = False
    corpus_count = 0
    db_status = "ok"
    try:
        with session_scope(engine) as session:
            ext = session.execute(
                text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
            ).scalar_one_or_none()
            pgvector_enabled = ext == "vector"
            corpus_count = TechniqueRetriever().count(session)
    except Exception:
        db_status = "unavailable"

    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        database=db_status,
        pgvector=pgvector_enabled,
        corpus_count=corpus_count,
    )
