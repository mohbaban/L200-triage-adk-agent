"""Explicit Pydantic v2 Input, Output, and Guided Error Schemas for Tool & Agent Validation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class GuidedToolError(BaseModel):
    """Structured error payload providing actionable recovery instructions to the LLM."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = "error"
    error_code: str = Field(..., description="Machine-readable error classification code.")
    retryable: bool = Field(..., description="Whether the LLM can self-correct and retry.")
    message: str = Field(..., description="Concise summary of what went wrong.")
    recovery_instruction: str = Field(
        ...,
        description="Step-by-step guidance telling the LLM how to fix its arguments or pivot.",
    )


class AssetLookupInput(BaseModel):
    """Validated input schema for corporate hardware asset warranty lookups."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(
        ...,
        pattern=r"^(LAPTOP|SERVER|MONITOR)-\d{3,5}$",
        description="Normalized uppercase asset tag such as 'LAPTOP-101' or 'SERVER-500'.",
    )


class DeviceWarrantyRecord(BaseModel):
    """Validated output schema returned when a corporate asset is found."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = "success"
    asset_id: str
    hardware_model: str
    assigned_department: str
    operational_state: Literal["Healthy", "Degraded", "Needs Repair", "Decommissioned"]
    warranty_status: Literal["Active", "Expired"]
    warranty_expiration_date: str
    replacement_cost_usd: float = Field(..., ge=0.0)


class RunbookSearchInput(BaseModel):
    """Validated input schema for searching IT remediation runbooks."""

    model_config = ConfigDict(extra="forbid")

    symptom_query: str = Field(
        ...,
        min_length=3,
        max_length=300,
        description="Technical symptom or failure keywords (e.g., 'battery swelling' or 'VPN TLS').",
    )
    category: Literal["hardware", "network", "access", "general"] = Field(
        default="general",
        description="Runbook domain filter.",
    )


class RunbookArticle(BaseModel):
    """Single runbook article retrieved from Vertex AI Search / Firestore."""

    model_config = ConfigDict(extra="forbid")

    runbook_id: str
    title: str
    category: str
    remediation_steps: list[str]
    sla_target_hours: int


class RunbookSearchResponse(BaseModel):
    """Validated output schema for runbook knowledge retrieval."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["success"] = "success"
    source_backend: str
    matched_count: int
    articles: list[RunbookArticle]


class PriorityIncidentInput(BaseModel):
    """Validated input schema for creating a priority IT incident ticket."""

    model_config = ConfigDict(extra="forbid")

    requester_id: str = Field(
        ...,
        min_length=2,
        max_length=64,
        description="Employee username or requester identifier (e.g., 'alice.chen').",
    )
    asset_id: str = Field(
        ...,
        pattern=r"^(LAPTOP|SERVER|MONITOR)-\d{3,5}$",
        description="Affected corporate asset tag (e.g., 'LAPTOP-202').",
    )
    severity: Literal["P1", "P2", "P3", "P4"] = Field(
        ...,
        description="Incident priority level from P1 (critical outage) to P4 (minor request).",
    )
    issue_summary: str = Field(
        ...,
        min_length=10,
        max_length=500,
        description="Scrubbed, technical summary of the hardware or software issue.",
    )


class PriorityIncidentResponse(BaseModel):
    """Validated output schema confirming persistent incident ticket creation."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["created"] = "created"
    ticket_id: str
    asset_id: str
    severity: Literal["P1", "P2", "P3", "P4"]
    assigned_queue: str
    storage_backend: str


class HardwareReplacementInput(BaseModel):
    """Validated input schema for requesting hardware replacement procurement."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(
        ...,
        pattern=r"^(LAPTOP|SERVER|MONITOR)-\d{3,5}$",
        description="Existing asset tag being replaced (e.g., 'LAPTOP-202').",
    )
    replacement_model: str = Field(
        ...,
        min_length=3,
        max_length=120,
        description="Target replacement hardware model (e.g., 'Workstation Pro 16').",
    )
    estimated_cost_usd: float = Field(
        ...,
        gt=0.0,
        le=50000.0,
        description="Estimated procurement cost in USD. Orders > $1,000 require HITL approval.",
    )
    justification: str = Field(
        ...,
        min_length=10,
        max_length=500,
        description="Business and technical justification for replacement.",
    )
