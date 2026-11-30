"""Export request metrics without changing MLflow's trace provider."""

from __future__ import annotations

import os
import time
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Protocol

from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import Histogram, MeterProvider
from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    PeriodicExportingMetricReader,
)

Scope = MutableMapping[str, object]
Message = MutableMapping[str, object]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class _DurationHistogram(Protocol):
    """Minimal histogram interface used by the middleware."""

    def record(self, amount: float, attributes: dict[str, object] | None = None) -> None:
        """Record one observation."""


class _MiddlewareHost(Protocol):
    """ASGI app host that accepts Starlette-style middleware registration."""

    def add_middleware(self, middleware_cls: type[object], **kwargs: object) -> None:
        """Register middleware on the application."""


def configure_http_metrics(app: _MiddlewareHost) -> MeterProvider | None:
    """Record HTTP request counts and duration when App telemetry is configured."""
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return None

    exporter = OTLPMetricExporter(preferred_temporality={Histogram: AggregationTemporality.DELTA})
    reader = PeriodicExportingMetricReader(exporter, export_interval_millis=30000)
    provider = MeterProvider(metric_readers=[reader])
    duration = provider.get_meter("model_risk_agent.http").create_histogram(
        "app.http.request.duration", unit="s", description="HTTP request duration"
    )
    app.add_middleware(HttpMetricsMiddleware, duration=duration)
    return provider


class HttpMetricsMiddleware:
    """Measure completed HTTP responses, including errors, without recording payloads."""

    def __init__(self, app: ASGIApp, duration: _DurationHistogram) -> None:
        self.app = app
        self.duration = duration

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """ASGI middleware entrypoint that records duration for HTTP requests."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        start = time.perf_counter()
        status = 500

        async def send_response(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                raw_status = message.get("status", 500)
                status = int(raw_status) if isinstance(raw_status, (int, str)) else 500
            await send(message)

        try:
            await self.app(scope, receive, send_response)
        finally:
            route = scope.get("route")
            self.duration.record(
                time.perf_counter() - start,
                {
                    "http.route": getattr(route, "path", "<unmatched>"),
                    "http.request.method": str(scope.get("method", "UNKNOWN")),
                    "http.response.status_code": status,
                },
            )
