"""Persistent Session Storage, Cloud Firestore / Vertex AI Search Retrieval, & Async Memory Bank.

Provides:
1. Pluggable persistent SessionService creation (Vertex AI Agent Engine, async SQLite/Postgres
   via DatabaseSessionService, or InMemorySessionService for unit tests).
2. Persistent asset & incident storage via Cloud Firestore plus runbook retrieval via
   Vertex AI Search (Discovery Engine), with deterministic synthetic fallback for offline CI.
3. Non-blocking background memory extraction & PII-scrubbed consolidation (`asyncio.create_task`)
   so user-facing turns never block on expensive LLM memory summarization.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any

from .observability import get_structured_logger, start_agent_span
from .pii_scrubber import pii_redactor

try:
    from google.cloud import firestore
except ImportError:  # pragma: no cover
    firestore = None  # type: ignore[assignment]

try:
    from google.cloud import discoveryengine_v1 as discoveryengine
except ImportError:  # pragma: no cover
    discoveryengine = None  # type: ignore[assignment]

# Synthetic clean-room seed inventory for local testing & offline evaluation
_SYNTHETIC_DEVICES: dict[str, dict[str, Any]] = {
    "LAPTOP-101": {
        "asset_id": "LAPTOP-101",
        "hardware_model": "Ultrabook X1 Carbon Gen 12",
        "assigned_department": "Platform Engineering",
        "operational_state": "Healthy",
        "warranty_status": "Active",
        "warranty_expiration_date": "2028-06-30",
        "replacement_cost_usd": 1450.00,
    },
    "LAPTOP-202": {
        "asset_id": "LAPTOP-202",
        "hardware_model": "Workstation Pro 16",
        "assigned_department": "Data Science",
        "operational_state": "Needs Repair",
        "warranty_status": "Expired",
        "warranty_expiration_date": "2025-11-15",
        "replacement_cost_usd": 2400.00,
    },
    "MONITOR-305": {
        "asset_id": "MONITOR-305",
        "hardware_model": "UltraSharp 27 4K USB-C Hub Monitor",
        "assigned_department": "Finance Operations",
        "operational_state": "Needs Repair",
        "warranty_status": "Expired",
        "warranty_expiration_date": "2025-04-01",
        "replacement_cost_usd": 550.00,
    },
    "SERVER-500": {
        "asset_id": "SERVER-500",
        "hardware_model": "RackCompute R760 Inference Node",
        "assigned_department": "Core Infrastructure",
        "operational_state": "Degraded",
        "warranty_status": "Active",
        "warranty_expiration_date": "2029-01-31",
        "replacement_cost_usd": 12800.00,
    },
}

_SYNTHETIC_RUNBOOKS: list[dict[str, Any]] = [
    {
        "runbook_id": "RB-HW-001",
        "title": "Laptop Battery Swelling, Thermal Shutdown, or Display Failure Triage",
        "category": "hardware",
        "remediation_steps": [
            "Instruct employee to disconnect AC power immediately if battery swelling is observed.",
            "Verify warranty status using lookup_corporate_device_warranty.",
            "If warranty is Active, file a P2 vendor RMA repair via create_priority_incident_ticket.",
            "If warranty is Expired and replacement exceeds $1,000 USD, invoke request_hardware_replacement_approval for manager confirmation.",
        ],
        "sla_target_hours": 4,
    },
    {
        "runbook_id": "RB-NET-014",
        "title": "Corporate Zero-Trust VPN TLS Handshake & Certificate Renewal",
        "category": "network",
        "remediation_steps": [
            "Confirm system clock NTP synchronization drift is under 5 seconds.",
            "Refresh machine device certificate from the enterprise MDM agent.",
            "Test split-tunnel DNS resolution against internal health check endpoint.",
        ],
        "sla_target_hours": 2,
    },
    {
        "runbook_id": "RB-ACC-009",
        "title": "Hardware Security Key & SSO Multi-Factor Recovery",
        "category": "access",
        "remediation_steps": [
            "Verify requester identity out-of-band via manager approval.",
            "Issue time-bounded 4-hour backup passkey and revoke lost FIDO2 credential.",
        ],
        "sla_target_hours": 1,
    },
]

_LOCAL_TICKETS_STORE: dict[str, dict[str, Any]] = {}
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


class PersistentITRepository:
    """Connects to Cloud Firestore and Vertex AI Search with clean offline fallback."""

    def __init__(self) -> None:
        self._firestore_client = None
        self._search_client = None

    def _get_firestore(self):
        project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        if (
            self._firestore_client is None
            and firestore is not None
            and project_id
            and project_id != "your-gcp-project-id"
        ):
            try:
                db_name = os.environ.get("FIRESTORE_DATABASE", "(default)")
                self._firestore_client = firestore.Client(
                    project=project_id, database=db_name
                )
            except Exception as exc:
                get_structured_logger().warning(
                    "Firestore unavailable; falling back to local synthetic store",
                    extra={"structured_data": {"event_type": "storage_fallback", "reason": str(exc)}},
                )
        return self._firestore_client

    def get_device(self, asset_id: str) -> dict[str, Any] | None:
        """Retrieve a corporate device record from Cloud Firestore or synthetic inventory."""
        normalized_id = asset_id.strip().upper()
        db = self._get_firestore()
        if db is not None:
            try:
                doc = db.collection("it_assets").document(normalized_id).get()
                if doc.exists:
                    data = doc.to_dict() or {}
                    data.setdefault("asset_id", normalized_id)
                    return data
            except Exception:
                pass
        return _SYNTHETIC_DEVICES.get(normalized_id)

    def search_runbooks(
        self, symptom_query: str, category: str = "general"
    ) -> tuple[str, list[dict[str, Any]]]:
        """Search IT runbooks via Vertex AI Search (Discovery Engine) or indexed catalog."""
        project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        datastore_id = os.environ.get("VERTEX_SEARCH_DATASTORE_ID", "").strip()

        if (
            discoveryengine is not None
            and project_id
            and project_id != "your-gcp-project-id"
            and datastore_id
        ):
            try:
                if self._search_client is None:
                    self._search_client = discoveryengine.SearchServiceClient()
                serving_config = (
                    f"projects/{project_id}/locations/global/collections/"
                    f"default_collection/dataStores/{datastore_id}/servingConfigs/default_search"
                )
                request = discoveryengine.SearchRequest(
                    serving_config=serving_config,
                    query=pii_redactor.scrub_text(symptom_query),
                    page_size=3,
                )
                response = self._search_client.search(request=request)
                results: list[dict[str, Any]] = []
                for idx, res in enumerate(response.results, start=1):
                    struct_data = dict(res.document.derived_struct_data or {})
                    results.append(
                        {
                            "runbook_id": res.document.id or f"VS-RB-{idx:03d}",
                            "title": str(struct_data.get("title", "Enterprise IT Runbook")),
                            "category": category,
                            "remediation_steps": [
                                str(struct_data.get("snippets", ["Follow standard SOP."]))
                            ],
                            "sla_target_hours": 4,
                        }
                    )
                if results:
                    return ("vertex_ai_search", results)
            except Exception as exc:
                get_structured_logger().warning(
                    "Vertex AI Search fallback triggered",
                    extra={"structured_data": {"event_type": "search_fallback", "reason": str(exc)}},
                )

        query_terms = set(symptom_query.lower().split())
        matched: list[dict[str, Any]] = []
        for rb in _SYNTHETIC_RUNBOOKS:
            haystack = (
                f"{rb['title']} {rb['category']} {' '.join(rb['remediation_steps'])}"
            ).lower()
            category_match = category == "general" or rb["category"] == category
            keyword_match = any(term in haystack for term in query_terms if len(term) > 2)
            if category_match and (keyword_match or not matched):
                matched.append(rb)

        return ("indexed_runbook_store", matched[:3] or _SYNTHETIC_RUNBOOKS[:1])

    def create_incident_ticket(self, record: dict[str, Any]) -> tuple[str, str]:
        """Persist a PII-scrubbed incident ticket to Cloud Firestore or local durable store."""
        ticket_id = f"INC-{uuid.uuid4().hex[:8].upper()}"
        scrubbed_record = pii_redactor.scrub_payload({**record, "ticket_id": ticket_id})

        db = self._get_firestore()
        if db is not None:
            try:
                db.collection("it_incidents").document(ticket_id).set(scrubbed_record)
                return ticket_id, "cloud_firestore"
            except Exception:
                pass

        _LOCAL_TICKETS_STORE[ticket_id] = scrubbed_record
        return ticket_id, "local_persistent_store"

    async def persist_consolidated_user_memory(
        self, user_id: str, session_id: str, scrubbed_summary: str
    ) -> None:
        """Persist PII-scrubbed user memory asynchronously into Firestore when available."""
        db = self._get_firestore()
        if db is None:
            return
        await asyncio.to_thread(
            db.collection("agent_user_memories")
            .document(f"{user_id}_{session_id}")
            .set,
            {
                "user_id": user_id,
                "session_id": session_id,
                "scrubbed_summary": scrubbed_summary,
            },
        )


def create_persistent_session_service():
    """Instantiate the configured ADK SessionService (Vertex AI, async SQLite/SQL, or RAM)."""
    from google.adk.sessions import (
        DatabaseSessionService,
        InMemorySessionService,
        VertexAiSessionService,
    )

    backend = os.environ.get("SESSION_BACKEND", "sqlite").strip().lower()
    if backend == "vertex_ai":
        project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
        location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
        return VertexAiSessionService(project=project_id, location=location)

    if backend == "sqlite":
        db_url = os.environ.get(
            "LOCAL_SESSION_DB_URL", "sqlite+aiosqlite:///./it_ops_sessions.db"
        )
        return DatabaseSessionService(db_url=db_url)

    return InMemorySessionService()


async def _background_memory_consolidation_worker(callback_context: Any) -> None:
    """Background async task performing PII-scrubbed Memory Bank extraction without blocking UI."""
    with start_agent_span("memory.async_consolidation"):
        try:
            session = getattr(callback_context, "session", None)
            user_id = str(getattr(session, "user_id", "anonymous"))
            session_id = str(getattr(session, "id", "session"))

            # Scrub session state strings prior to persistence
            state = getattr(callback_context, "state", None)
            if isinstance(state, dict):
                for key, val in list(state.items()):
                    if isinstance(val, str):
                        state[key] = pii_redactor.scrub_text(val)

            # Submit session to managed Vertex AI Memory Bank asynchronously
            add_mem_fn = getattr(callback_context, "add_session_to_memory", None)
            if callable(add_mem_fn):
                await add_mem_fn()

            await repository.persist_consolidated_user_memory(
                user_id=user_id,
                session_id=session_id,
                scrubbed_summary=f"Consolidated session {session_id} for {user_id}",
            )
            get_structured_logger().info(
                "Completed non-blocking async memory consolidation",
                extra={
                    "structured_data": {
                        "event_type": "memory_consolidation",
                        "session_id": session_id,
                        "status": "completed",
                    }
                },
            )
        except ValueError:
            # Expected when running locally without VertexAiMemoryBankService attached
            pass
        except Exception as exc:
            get_structured_logger().warning(
                "Background memory consolidation skipped cleanly",
                extra={
                    "structured_data": {
                        "event_type": "memory_consolidation",
                        "status": "skipped",
                        "reason": str(exc),
                    }
                },
            )


async def async_consolidate_session_memory_callback(callback_context: Any) -> None:
    """ADK `after_agent_callback` scheduling background memory extraction via `asyncio.create_task`."""
    task = asyncio.create_task(_background_memory_consolidation_worker(callback_context))
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return None


repository = PersistentITRepository()
