"""FastAPI application factory for the guardrail proxy & observability service."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from anthropic import Anthropic
from fastapi import FastAPI
from sqlalchemy import Engine

from app.api.middleware import GuardrailProxyMiddleware
from app.api.routes import health, observability, proxy
from app.config import settings
from app.db.session import get_engine, init_db


def _default_client_factory() -> Anthropic:
    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not configured")
    return Anthropic(
        api_key=settings.anthropic_api_key,
        timeout=60.0,
        max_retries=3,
    )


def create_app(
    *,
    engine: Engine | None = None,
    client_factory: Callable[[], Any] | None = None,
    auto_init_db: bool = True,
) -> FastAPI:
    db_engine = engine or get_engine()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if auto_init_db:
            try:
                init_db(db_engine)
            except Exception:
                # Allow service startup even before DB is ready; /health reports status.
                pass
        yield

    application = FastAPI(
        title="Guardrail Lab Proxy & Observability API",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.engine = db_engine
    application.state.client_factory = client_factory or _default_client_factory

    application.add_middleware(GuardrailProxyMiddleware)
    application.include_router(health.router)
    application.include_router(proxy.router)
    application.include_router(observability.router)
    return application


app = create_app()
