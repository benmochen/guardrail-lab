"""FastAPI HTTP middleware for guardrail proxy headers and payload bounds."""

from __future__ import annotations

import time
import uuid

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

MAX_PROXY_BODY_BYTES = 64 * 1024


class GuardrailProxyMiddleware(BaseHTTPMiddleware):
    """Enforces payload size bounds and attaches latency/tracing headers."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        request_id = request.headers.get("X-Request-Id") or str(uuid.uuid4())
        started = time.perf_counter()

        if request.url.path.startswith("/proxy/"):
            content_length = request.headers.get("content-length")
            if content_length and content_length.isdigit():
                if int(content_length) > MAX_PROXY_BODY_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "error": "payload_too_large",
                            "max_bytes": MAX_PROXY_BODY_BYTES,
                        },
                    )
            body = await request.body()
            if len(body) > MAX_PROXY_BODY_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={
                        "error": "payload_too_large",
                        "max_bytes": MAX_PROXY_BODY_BYTES,
                    },
                )

        response = await call_next(request)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        response.headers["X-Guardrail-Request-Id"] = request_id
        response.headers["X-Guardrail-Latency-Ms"] = str(elapsed_ms)
        if request.url.path.startswith("/proxy/"):
            response.headers.setdefault("X-Guardrail-Enforced", "true")
        return response
