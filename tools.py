"""Production ADK Function Tools with Explicit Pydantic Validation, Guided Errors, & HITL Stops.

Note on `tool_context: ToolContext`:
Per Google ADK schema conventions, `tool_context` is typed as `ToolContext`, placed as the
final parameter, and intentionally omitted from docstring `Args:` sections so ADK injects it
at runtime while keeping it hidden from the LLM-facing OpenAPI tool schema.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

from google.adk.tools import ToolContext
from pydantic import ValidationError

from .memory_and_storage import repository
from .observability import audit_intent_and_outcome
from .pii_scrubber import pii_redactor
from .schemas import (
    AssetLookupInput,
    DeviceWarrantyRecord,
    GuidedToolError,
    HardwareReplacementInput,
    PriorityIncidentInput,
    PriorityIncidentResponse,
    RunbookArticle,
    RunbookSearchInput,
    RunbookSearchResponse,
)
from .secrets import default_secret_resolver

HIGH_VALUE_APPROVAL_THRESHOLD_USD: float = 1000.0


@audit_intent_and_outcome
def lookup_corporate_device_warranty(
    asset_id: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Retrieve hardware model, operational health, warranty status, and replacement cost for an IT asset.

    Args:
        asset_id: Corporate hardware asset tag formatted as 'LAPTOP-NNN', 'MONITOR-NNN',
            or 'SERVER-NNN' (for example, 'LAPTOP-101' or 'LAPTOP-202').

    Returns:
        Dictionary matching `DeviceWarrantyRecord` on success or `GuidedToolError` with
        self-correction instructions when the asset tag format is invalid or not found.
    """
    normalized = asset_id.strip().upper()
    try:
        validated_in = AssetLookupInput(asset_id=normalized)
    except ValidationError:
        return GuidedToolError(
            error_code="INVALID_ASSET_ID_FORMAT",
            retryable=True,
            message=f"Asset identifier '{asset_id}' does not match corporate format.",
            recovery_instruction=(
                "Format `asset_id` as uppercase '<TYPE>-<DIGITS>' where TYPE is LAPTOP, "
                "MONITOR, or SERVER (e.g., 'LAPTOP-101', 'LAPTOP-202', 'SERVER-500') and retry."
            ),
        ).model_dump()

    record = repository.get_device(validated_in.asset_id)
    if record is None:
        return GuidedToolError(
            error_code="ASSET_NOT_FOUND",
            retryable=True,
            message=f"Asset '{validated_in.asset_id}' was not found in the IT inventory.",
            recovery_instruction=(
                "Confirm the exact asset tag on the employee's chassis label (known demo tags: "
                "LAPTOP-101, LAPTOP-202, MONITOR-305, SERVER-500) before retrying."
            ),
        ).model_dump()

    validated_out = DeviceWarrantyRecord(
        asset_id=record["asset_id"],
        hardware_model=record["hardware_model"],
        assigned_department=record["assigned_department"],
        operational_state=record["operational_state"],
        warranty_status=record["warranty_status"],
        warranty_expiration_date=record["warranty_expiration_date"],
        replacement_cost_usd=float(record["replacement_cost_usd"]),
    ).model_dump()

    if tool_context is not None and hasattr(tool_context, "state"):
        tool_context.state["last_inspected_asset"] = validated_out["asset_id"]
        tool_context.state["user:last_department"] = validated_out["assigned_department"]

    return validated_out


@audit_intent_and_outcome
def search_it_remediation_runbooks(
    symptom_query: str,
    category: str = "general",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search enterprise IT troubleshooting runbooks in Vertex AI Search / Firestore by symptom.

    Args:
        symptom_query: Concise symptom keywords describing the failure (e.g., 'battery swelling',
            'broken screen', or 'VPN TLS handshake').
        category: Optional domain filter; must be one of 'hardware', 'network', 'access', or 'general'.

    Returns:
        Dictionary matching `RunbookSearchResponse` containing step-by-step SOP articles,
        or `GuidedToolError` if parameters fail schema validation.
    """
    normalized_cat = category.strip().lower()
    try:
        validated_in = RunbookSearchInput(
            symptom_query=pii_redactor.scrub_text(symptom_query.strip()),
            category=normalized_cat,  # type: ignore[arg-type]
        )
    except ValidationError:
        return GuidedToolError(
            error_code="INVALID_RUNBOOK_QUERY",
            retryable=True,
            message=f"Invalid runbook search parameters (category='{category}').",
            recovery_instruction=(
                "Provide at least 3 characters in `symptom_query` and set `category` "
                "to one of: 'hardware', 'network', 'access', or 'general'."
            ),
        ).model_dump()

    backend_name, raw_articles = repository.search_runbooks(
        symptom_query=validated_in.symptom_query,
        category=validated_in.category,
    )
    articles = [RunbookArticle(**item) for item in raw_articles]
    return RunbookSearchResponse(
        source_backend=backend_name,
        matched_count=len(articles),
        articles=articles,
    ).model_dump()


@audit_intent_and_outcome
def create_priority_incident_ticket(
    requester_id: str,
    asset_id: str,
    severity: str,
    issue_summary: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Create and persist a priority IT support incident ticket in Cloud Firestore.

    Args:
        requester_id: Employee username or identifier filing the ticket (e.g., 'alice.chen').
        asset_id: Affected corporate hardware tag (e.g., 'LAPTOP-202').
        severity: Incident priority level; must be 'P1', 'P2', 'P3', or 'P4'.
        issue_summary: Concise technical description of the symptom (minimum 10 characters).

    Returns:
        Dictionary matching `PriorityIncidentResponse` with the generated `INC-...` ticket ID,
        or `GuidedToolError` if input validation fails.
    """
    scrubbed_summary = pii_redactor.scrub_text(issue_summary.strip())
    scrubbed_requester = pii_redactor.scrub_text(requester_id.strip())

    try:
        validated_in = PriorityIncidentInput(
            requester_id=scrubbed_requester,
            asset_id=asset_id.strip().upper(),
            severity=severity.strip().upper(),  # type: ignore[arg-type]
            issue_summary=scrubbed_summary,
        )
    except ValidationError as exc:
        return GuidedToolError(
            error_code="INVALID_INCIDENT_PAYLOAD",
            retryable=True,
            message=f"Incident ticket validation failed: {exc.errors()[0]['msg']}",
            recovery_instruction=(
                "Ensure `asset_id` matches 'LAPTOP-NNN'/'SERVER-NNN'/'MONITOR-NNN', "
                "`severity` is one of 'P1'|'P2'|'P3'|'P4', and `issue_summary` has >= 10 characters."
            ),
        ).model_dump()

    # Resolve optional downstream webhook token from Secret Manager (never hardcoded)
    secret_id = os.environ.get(
        "SECRET_MANAGER_TICKET_WEBHOOK_ID", "it-ops-ticket-webhook-token"
    )
    _webhook_configured = bool(
        default_secret_resolver.get_secret(
            secret_id, env_fallback_var="IT_OPS_TICKET_WEBHOOK_TOKEN"
        )
    )

    queue_map = {
        "P1": "SRE-Critical-Response",
        "P2": "IT-Hardware-Rapid-Dispatch",
        "P3": "IT-Standard-Support",
        "P4": "IT-Backlog-Triage",
    }
    assigned_queue = queue_map[validated_in.severity]
    ticket_id, storage_backend = repository.create_incident_ticket(
        {
            **validated_in.model_dump(),
            "assigned_queue": assigned_queue,
            "webhook_notified": _webhook_configured,
        }
    )

    if tool_context is not None and hasattr(tool_context, "state"):
        tool_context.state["active_ticket_id"] = ticket_id

    return PriorityIncidentResponse(
        ticket_id=ticket_id,
        asset_id=validated_in.asset_id,
        severity=validated_in.severity,
        assigned_queue=assigned_queue,
        storage_backend=storage_backend,
    ).model_dump()


@audit_intent_and_outcome
def request_hardware_replacement_approval(
    asset_id: str,
    replacement_model: str,
    estimated_cost_usd: float,
    justification: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Submit a hardware replacement procurement order with Human-in-the-Loop (HITL) cost gating.

    Orders <= $1,000.00 USD are auto-approved immediately. High-value orders exceeding
    $1,000.00 USD trigger an explicit ADK `request_confirmation` pause requiring human
    manager approval before fulfillment can proceed.

    Args:
        asset_id: Existing corporate asset tag being replaced (e.g., 'LAPTOP-202').
        replacement_model: Requested replacement hardware model name.
        estimated_cost_usd: Estimated replacement cost in USD (positive number).
        justification: Business and technical reason for replacing the hardware.

    Returns:
        Dictionary with `status` set to `'approved'`, `'pending_human_approval'`,
        `'rejected'`, or `'error'`.
    """
    try:
        validated_in = HardwareReplacementInput(
            asset_id=asset_id.strip().upper(),
            replacement_model=replacement_model.strip(),
            estimated_cost_usd=float(estimated_cost_usd),
            justification=pii_redactor.scrub_text(justification.strip()),
        )
    except ValidationError as exc:
        return GuidedToolError(
            error_code="INVALID_REPLACEMENT_REQUEST",
            retryable=True,
            message=f"Replacement order validation failed: {exc.errors()[0]['msg']}",
            recovery_instruction=(
                "Provide a valid `asset_id` ('LAPTOP-202'), positive `estimated_cost_usd`, "
                "and a `justification` of at least 10 characters."
            ),
        ).model_dump()

    # Low-cost accessories / monitors (<= $1,000 USD) auto-approve without interrupting humans
    if validated_in.estimated_cost_usd <= HIGH_VALUE_APPROVAL_THRESHOLD_USD:
        order_id = f"PO-{uuid.uuid4().hex[:8].upper()}"
        return {
            "status": "approved",
            "approval_mode": "auto_below_threshold",
            "purchase_order_id": order_id,
            "asset_id": validated_in.asset_id,
            "replacement_model": validated_in.replacement_model,
            "approved_cost_usd": validated_in.estimated_cost_usd,
        }

    # High-stakes action (> $1,000 USD): enforce explicit 2-pass Human-in-the-Loop confirmation
    if tool_context is None:
        return GuidedToolError(
            error_code="MISSING_HITL_CONTEXT",
            retryable=False,
            message="High-value replacement requires an active ADK ToolContext for confirmation.",
            recovery_instruction="Invoke this tool through an ADK Runner with ResumabilityConfig enabled.",
        ).model_dump()

    # PASS 1: No human confirmation recorded yet -> pause execution via `adk_request_confirmation`
    if getattr(tool_context, "tool_confirmation", None) is None:
        tool_context.request_confirmation(
            hint=(
                f"Manager approval required: Replace {validated_in.asset_id} with "
                f"{validated_in.replacement_model} for ${validated_in.estimated_cost_usd:,.2f} USD?"
            ),
            payload=validated_in.model_dump(),
        )
        return {
            "status": "pending_human_approval",
            "asset_id": validated_in.asset_id,
            "replacement_model": validated_in.replacement_model,
            "estimated_cost_usd": validated_in.estimated_cost_usd,
            "message": (
                f"Paused procurement of {validated_in.replacement_model} "
                f"(${validated_in.estimated_cost_usd:,.2f} USD > $1,000.00 threshold) "
                "pending human manager confirmation."
            ),
        }

    # PASS 2: Resumed after human manager decision
    if bool(tool_context.tool_confirmation.confirmed):
        order_id = f"PO-{uuid.uuid4().hex[:8].upper()}"
        return {
            "status": "approved",
            "approval_mode": "human_manager_confirmed",
            "purchase_order_id": order_id,
            "asset_id": validated_in.asset_id,
            "replacement_model": validated_in.replacement_model,
            "approved_cost_usd": validated_in.estimated_cost_usd,
        }

    return {
        "status": "rejected",
        "asset_id": validated_in.asset_id,
        "estimated_cost_usd": validated_in.estimated_cost_usd,
        "recovery_instruction": (
            "Manager declined the high-cost replacement order. Offer temporary loaner pool "
            "hardware and file a standard P3 repair ticket via `create_priority_incident_ticket`."
        ),
    }


def exit_compliance_review_loop(
    audit_summary: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Terminate the iterative self-evaluation compliance loop once the plan passes all checks.

    Args:
        audit_summary: Brief explanation confirming PII hygiene, warranty accuracy, and HITL rules.

    Returns:
        Confirmation dictionary signaling ADK `LoopAgent` escalation.
    """
    tool_context.actions.escalate = True
    return {
        "status": "compliance_verified",
        "audit_summary": pii_redactor.scrub_text(audit_summary),
    }
