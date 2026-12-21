"""Structured request logging."""

import json
import logging
import time
import uuid
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger(__name__)

# Polled by the container healthcheck and Prometheus; logging them would drown real traffic.
_QUIET_PATHS = ("/v1/healthz", "/metrics")


class LoggingMiddleware(BaseHTTPMiddleware):
    """Middleware for structured request/response logging."""

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        """Process request and log details."""
        if request.url.path.startswith(_QUIET_PATHS):
            return await call_next(request)
        request_id = str(uuid.uuid4())
        start_time = time.time()

        request.state.request_id = request_id

        log_data = {
            "event": "request_started",
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "client": request.client.host if request.client else None,
        }
        logger.info(json.dumps(log_data))

        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception:
            logger.exception("Request failed")
            raise
        finally:
            log_data = {
                "event": "request_completed",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "duration_ms": (time.time() - start_time) * 1000,
            }
            logger.info(json.dumps(log_data))

        return response
