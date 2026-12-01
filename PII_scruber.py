"""Active PII Redaction pipeline for prompts, structured logs, and persistent memory.

Combines Google Cloud Sensitive Data Protection (Cloud DLP API) when enabled in GCP
with deterministic, zero-latency regex scrubbers so sensitive tokens (SSNs, credit cards,
emails, phone numbers, and API/Bearer secrets) never leak into LLM calls, logs, or Memory Bank.
"""

from __future__ import annotations

import os
import re
from typing import Any

try:
    from google.cloud import dlp_v2
except ImportError:  # pragma: no cover - optional in lightweight local envs
    dlp_v2 = None  # type: ignore[assignment]

_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # US Social Security Numbers (XXX-XX-XXXX)
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    # Payment / Credit Card numbers (13-16 digits with spaces or hyphens)
    (
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{1,4}\b"),
        "[REDACTED_PAYMENT_CARD]",
    ),
    # Bearer tokens & API keys (AIza..., sk-..., Bearer ...)
    (
        re.compile(
            r"(?:Bearer\s+[A-Za-z0-9\-._~+/]+=*|AIza[0-9A-Za-z\-_]{20,}|sk-[A-Za-z0-9]{20,})"
        ),
        "[REDACTED_CREDENTIAL]",
    ),
    # Email addresses
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    # North American & international phone numbers
    (
        re.compile(
            r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
        ),
        "[REDACTED_PHONE]",
    ),
)


class PIIRedactor:
    """Scrubs sensitive PII across strings, nested dicts, lists, and log records."""

    def __init__(
        self,
        project_id: str | None = None,
        enable_cloud_dlp: bool | None = None,
    ) -> None:
        self._project_id = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        if enable_cloud_dlp is None:
            enable_cloud_dlp = (
                os.environ.get("ENABLE_CLOUD_DLP_REDACTION", "false").lower() == "true"
            )
        self._enable_cloud_dlp = enable_cloud_dlp
        self._dlp_client = None

    def _get_dlp_client(self):
        if (
            self._dlp_client is None
            and self._enable_cloud_dlp
            and dlp_v2 is not None
            and self._project_id
        ):
            self._dlp_client = dlp_v2.DlpServiceClient()
        return self._dlp_client

    def scrub_text(self, text: str) -> str:
        """Redact sensitive PII tokens from a raw text string."""
        if not text:
            return text

        # 1. Always apply fast deterministic local regex scrubbing first
        sanitized = text
        for pattern, replacement in _PII_PATTERNS:
            sanitized = pattern.sub(replacement, sanitized)

        # 2. Optionally run Google Cloud Sensitive Data Protection (DLP) de-identification
        client = self._get_dlp_client()
        if client is not None and self._project_id:
            try:
                parent = f"projects/{self._project_id}/locations/global"
                inspect_config = {
                    "info_types": [
                        {"name": "EMAIL_ADDRESS"},
                        {"name": "PHONE_NUMBER"},
                        {"name": "US_SOCIAL_SECURITY_NUMBER"},
                        {"name": "CREDIT_CARD_NUMBER"},
                        {"name": "PERSON_NAME"},
                    ]
                }
                deidentify_config = {
                    "info_type_transformations": {
                        "transformations": [
                            {
                                "primitive_transformation": {
                                    "replace_with_info_type_config": {}
                                }
                            }
                        ]
                    }
                }
                response = client.deidentify_content(
                    request={
                        "parent": parent,
                        "inspect_config": inspect_config,
                        "deidentify_config": deidentify_config,
                        "item": {"value": sanitized},
                    }
                )
                if response and response.item and response.item.value:
                    sanitized = response.item.value
            except Exception:
                # Preserve deterministic regex-scrubbed output if DLP RPC is unreachable
                pass

        return sanitized

    def scrub_payload(self, value: Any) -> Any:
        """Recursively scrub PII from arbitrary JSON-like dictionaries, lists, and strings."""
        if isinstance(value, str):
            return self.scrub_text(value)
        if isinstance(value, dict):
            return {str(k): self.scrub_payload(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.scrub_payload(item) for item in value]
        return value


pii_redactor = PIIRedactor()
