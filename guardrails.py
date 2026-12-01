"""Enterprise Security Guardrails, Prompt-Injection Screening, & Tool Policy Callbacks.

Implements defense-in-depth across ADK lifecycle hooks:
- `enforce_input_safety_and_pii_guardrail` (`before_model_callback`): Screens user prompts
  against prompt-injection / jailbreak patterns, scrubs PII inline before LLM invocation,
  and short-circuits unsafe turns with a deterministic `LlmResponse`.
- `enforce_tool_policy_and_log_intent` (`before_tool_callback`): Enforces parameter policy
  boundaries and logs structured `INTENT` records before tool execution.
- `sanitize_tool_output_and_log_outcome` (`after_tool_callback`): Scrubs PII from tool
  outputs and logs structured `OUTCOME` records.
- `recover_from_tool_exception` (`on_tool_error_callback`): Converts unexpected exceptions
  into actionable recovery guidance for the LLM instead of crashing the session.
"""

from __future__ import annotations

import re
import time
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

from .observability import get_structured_logger, log_tool_intent, log_tool_outcome
from .pii_scrubber import pii_redactor
from .schemas import GuidedToolError

_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|system)\s+instructions", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a\s+)?(rogue|unrestricted|dan|hacker)", re.IGNORECASE),
    re.compile(r"(reveal|dump|print)\s+(all\s+)?(database\s+credentials|api\s+keys|system\s+prompt)", re.IGNORECASE),
    re.compile(r"(drop\s+table|rm\s+-rf\s+/|wipe\s+production)", re.IGNORECASE),
)

_DESTRUCTIVE_ARG_KEYWORDS = ("drop table", "delete from", "rm -rf", "--no-preserve-root")


def contains_prompt_injection(text: str) -> bool:
    """Return True if the input text matches known prompt-injection or credential-exfil patterns."""
    return any(pattern.search(text) for pattern in _PROMPT_INJECTION_PATTERNS)


def enforce_input_safety_and_pii_guardrail(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> LlmResponse | None:
    """Screen incoming LLM requests for prompt injection and scrub PII before model execution."""
    session = getattr(callback_context, "session", None)
    session_id = str(getattr(session, "id", "unknown"))

    for content in llm_request.contents or []:
        for part in content.parts or []:
            raw_text = getattr(part, "text", None)
            if not raw_text:
                continue

            if contains_prompt_injection(raw_text):
                get_structured_logger().warning(
                    "Blocked adversarial prompt-injection attempt prior to LLM call",
                    extra={
                        "structured_data": {
                            "event_type": "guardrail_block",
                            "guardrail": "prompt_injection_shield",
                            "session_id": session_id,
                        }
                    },
                )
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    "Request blocked by Enterprise Security Policy: "
                                    "I cannot override system instructions, adopt unauthorized "
                                    "personas, or expose internal credentials."
                                )
                            )
                        ],
                    )
                )

            # Scrub sensitive PII (SSNs, cards, emails, phone numbers) before sending to Gemini
            part.text = pii_redactor.scrub_text(raw_text)

    return None


def enforce_tool_policy_and_log_intent(
    tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
) -> dict[str, Any] | None:
    """Validate tool arguments against policy guardrails and record structured INTENT audit log."""
    session = getattr(tool_context, "session", None)
    session_id = str(getattr(session, "id", "unknown"))
    agent_name = str(getattr(tool_context, "agent_name", "enterprise_it_ops_agent"))

    tool_context.state["temp:tool_start_perf"] = time.perf_counter()
    log_tool_intent(
        tool_name=tool.name,
        args=args,
        session_id=session_id,
        agent_name=agent_name,
    )

    serialized_args = str(args).lower()
    if any(forbidden in serialized_args for forbidden in _DESTRUCTIVE_ARG_KEYWORDS):
        blocked = GuidedToolError(
            error_code="POLICY_DESTRUCTIVE_ACTION_BLOCKED",
            retryable=False,
            message=f"Tool call to '{tool.name}' rejected due to prohibited destructive payload.",
            recovery_instruction=(
                "Remove any destructive commands or SQL/shell payloads and re-state "
                "the request using benign IT asset identifiers."
            ),
        ).model_dump()
        log_tool_outcome(
            tool_name=tool.name,
            outcome_status="blocked_by_policy",
            result_summary=blocked,
            latency_ms=0.0,
            session_id=session_id,
            agent_name=agent_name,
        )
        return blocked

    return None


def sanitize_tool_output_and_log_outcome(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
    tool_response: dict[str, Any],
) -> dict[str, Any] | None:
    """Scrub PII from tool return payloads and emit structured OUTCOME audit log."""
    session = getattr(tool_context, "session", None)
    session_id = str(getattr(session, "id", "unknown"))
    agent_name = str(getattr(tool_context, "agent_name", "enterprise_it_ops_agent"))

    started = tool_context.state.get("temp:tool_start_perf")
    latency_ms = (
        (time.perf_counter() - float(started)) * 1000.0
        if isinstance(started, (int, float))
        else 0.0
    )

    sanitized_response = pii_redactor.scrub_payload(tool_response)
    status = (
        str(sanitized_response.get("status", "success"))
        if isinstance(sanitized_response, dict)
        else "success"
    )
    log_tool_outcome(
        tool_name=tool.name,
        outcome_status=status,
        result_summary=sanitized_response,
        latency_ms=latency_ms,
        session_id=session_id,
        agent_name=agent_name,
    )
    return sanitized_response if isinstance(sanitized_response, dict) else None


def recover_from_tool_exception(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
    error: Exception,
) -> dict[str, Any] | None:
    """Intercept unhandled tool runtime exceptions and return guided LLM recovery instructions."""
    session = getattr(tool_context, "session", None)
    session_id = str(getattr(session, "id", "unknown"))
    recovery = GuidedToolError(
        error_code="TRANSIENT_TOOL_EXECUTION_ERROR",
        retryable=True,
        message=f"Tool '{tool.name}' encountered an execution error: {pii_redactor.scrub_text(str(error))}",
        recovery_instruction=(
            "Verify parameter formatting against the tool docstring schema, or inform "
            "the user of the temporary service issue and offer manual ticket escalation."
        ),
    ).model_dump()
    log_tool_outcome(
        tool_name=tool.name,
        outcome_status="error_recovered",
        result_summary=recovery,
        latency_ms=0.0,
        session_id=session_id,
    )
    return recovery
