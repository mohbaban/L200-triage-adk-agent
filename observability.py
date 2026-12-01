"""Structured JSON Logging, Intent-vs-Outcome Capture, and OpenTelemetry Tracing.

Replaces unstructured console prints with Cloud-Logging-compatible JSON records,
automatically scrubs PII prior to emission, records explicit INTENT (pre-execution)
and OUTCOME (post-execution) audit events, and links OpenTelemetry distributed spans
to Google Cloud Trace.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import sys
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Any, Callable, TypeVar

from .pii_scrubber import pii_redactor

try:
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )
except ImportError:  # pragma: no cover - graceful fallback when OTEL SDK absent
    trace = None  # type: ignore[assignment]
    Resource = None  # type: ignore[assignment]
    TracerProvider = None  # type: ignore[assignment]
    BatchSpanProcessor = None  # type: ignore[assignment]
    SimpleSpanProcessor = None  # type: ignore[assignment]
    InMemorySpanExporter = None  # type: ignore[assignment]

try:
    from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
except ImportError:  # pragma: no cover
    CloudTraceSpanExporter = None  # type: ignore[assignment]

F = TypeVar("F", bound=Callable[..., Any])


class JsonStructuredFormatter(logging.Formatter):
    """Formats Python LogRecords into Google Cloud Logging structured JSON with PII scrubbing."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": pii_redactor.scrub_text(record.getMessage()),
        }
        structured_extra = getattr(record, "structured_data", None)
        if isinstance(structured_extra, dict):
            payload.update(pii_redactor.scrub_payload(structured_extra))

        trace_id, span_id = get_active_trace_context()
        if trace_id:
            project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
            if project_id:
                payload["logging.googleapis.com/trace"] = (
                    f"projects/{project_id}/traces/{trace_id}"
                )
            payload["trace_id"] = trace_id
            payload["span_id"] = span_id

        if record.exc_info:
            payload["exception"] = pii_redactor.scrub_text(
                self.formatException(record.exc_info)
            )
        return json.dumps(payload, default=str, sort_keys=True)


def get_structured_logger(name: str = "enterprise_it_ops_agent") -> logging.Logger:
    """Return a structured JSON logger configured without duplicate handlers."""
    logger = logging.getLogger(name)
    if not getattr(logger, "_json_configured", False):
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(JsonStructuredFormatter())
        logger.handlers.clear()
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        setattr(logger, "_json_configured", True)
    return logger


_in_memory_exporter = InMemorySpanExporter() if InMemorySpanExporter is not None else None
_tracing_initialized = False


def initialize_opentelemetry_tracing(
    service_name: str = "enterprise-it-ops-agent",
) -> None:
    """Configure OpenTelemetry TracerProvider with Cloud Trace export (when in GCP)."""
    global _tracing_initialized
    if _tracing_initialized or trace is None or TracerProvider is None:
        return

    resource = Resource.create(
        {
            "service.name": os.environ.get("OTEL_SERVICE_NAME", service_name),
            "service.version": "1.0.0",
        }
    )
    provider = TracerProvider(resource=resource)

    if _in_memory_exporter is not None and SimpleSpanProcessor is not None:
        provider.add_span_processor(SimpleSpanProcessor(_in_memory_exporter))

    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
    enable_cloud_trace = (
        os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY", "true").lower()
        == "true"
    )
    if (
        enable_cloud_trace
        and project_id
        and project_id != "your-gcp-project-id"
        and CloudTraceSpanExporter is not None
        and BatchSpanProcessor is not None
    ):
        try:
            cloud_exporter = CloudTraceSpanExporter(project_id=project_id)
            provider.add_span_processor(BatchSpanProcessor(cloud_exporter))
        except Exception as exc:
            get_structured_logger().warning(
                "CloudTraceSpanExporter unavailable; continuing with local OTEL spans",
                extra={"structured_data": {"event_type": "otel_init_fallback", "reason": str(exc)}},
            )

    trace.set_tracer_provider(provider)
    _tracing_initialized = True


def get_active_trace_context() -> tuple[str | None, str | None]:
    """Return hexadecimal (trace_id, span_id) from the active OpenTelemetry span, if any."""
    if trace is None:
        return None, None
    span = trace.get_current_span()
    if span is None:
        return None, None
    ctx = span.get_span_context()
    if ctx is None or not getattr(ctx, "is_valid", False):
        return None, None
    return f"{ctx.trace_id:032x}", f"{ctx.span_id:016x}"


@contextlib.contextmanager
def start_agent_span(
    span_name: str, attributes: dict[str, Any] | None = None
) -> Iterator[Any]:
    """Start a linked OpenTelemetry span with PII-scrubbed attributes."""
    initialize_opentelemetry_tracing()
    if trace is None:
        yield None
        return

    tracer = trace.get_tracer("enterprise_it_ops_agent")
    with tracer.start_as_current_span(span_name) as span:
        if attributes:
            clean_attrs = pii_redactor.scrub_payload(attributes)
            for key, val in clean_attrs.items():
                if isinstance(val, (str, bool, int, float)):
                    span.set_attribute(key, val)
                else:
                    span.set_attribute(key, json.dumps(val, default=str))
        yield span


def log_tool_intent(
    *,
    tool_name: str,
    args: dict[str, Any],
    session_id: str | None = None,
    agent_name: str | None = None,
) -> None:
    """Record the agent's explicit INTENT prior to executing an external tool action."""
    get_structured_logger().info(
        f"Tool execution intent recorded for {tool_name}",
        extra={
            "structured_data": {
                "event_type": "tool_audit",
                "audit_phase": "INTENT",
                "tool_name": tool_name,
                "intended_args": pii_redactor.scrub_payload(args),
                "session_id": session_id or "unknown",
                "agent_name": agent_name or "enterprise_it_ops_coordinator",
            }
        },
    )


def log_tool_outcome(
    *,
    tool_name: str,
    outcome_status: str,
    result_summary: Any,
    latency_ms: float,
    session_id: str | None = None,
    agent_name: str | None = None,
) -> None:
    """Record the actual OUTCOME and latency immediately after tool execution finishes."""
    get_structured_logger().info(
        f"Tool execution outcome recorded for {tool_name}: {outcome_status}",
        extra={
            "structured_data": {
                "event_type": "tool_audit",
                "audit_phase": "OUTCOME",
                "tool_name": tool_name,
                "outcome_status": outcome_status,
                "actual_outcome": pii_redactor.scrub_payload(result_summary),
                "latency_ms": round(latency_ms, 2),
                "session_id": session_id or "unknown",
                "agent_name": agent_name or "enterprise_it_ops_coordinator",
            }
        },
    )


def audit_intent_and_outcome(tool_fn: F) -> F:
    """Decorator wrapping synchronous tool functions with OTEL spans and INTENT/OUTCOME logs."""

    @functools.wraps(tool_fn)
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        tool_name = tool_fn.__name__
        visible_kwargs = {k: v for k, v in kwargs.items() if k != "tool_context"}
        tool_ctx = kwargs.get("tool_context")
        session_id = getattr(getattr(tool_ctx, "session", None), "id", None)

        with start_agent_span(
            f"execute_tool.{tool_name}",
            attributes={"gen_ai.tool.name": tool_name},
        ):
            log_tool_intent(
                tool_name=tool_name,
                args=visible_kwargs,
                session_id=session_id,
            )
            started = time.perf_counter()
            result = tool_fn(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            status = (
                str(result.get("status", "success"))
                if isinstance(result, dict)
                else "success"
            )
            log_tool_outcome(
                tool_name=tool_name,
                outcome_status=status,
                result_summary=result,
                latency_ms=elapsed_ms,
                session_id=session_id,
            )
            return result

    return _wrapper  # type: ignore[return-value]
