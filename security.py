"""Secure Secret Management via Google Cloud Secret Manager and ADC / SPIFFE Identity.

Zero API keys, tokens, or project identifiers are hardcoded in source code.
All sensitive runtime values resolve dynamically from Google Cloud Secret Manager
(with bounded in-memory TTL caching) or secure runtime environment injection.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

try:
    from google.cloud import secretmanager
except ImportError:  # pragma: no cover - optional when running offline unit tests
    secretmanager = None  # type: ignore[assignment]


@dataclass
class _CachedSecret:
    value: str
    expires_at_monotonic: float


class SecretManagerResolver:
    """Resolves secrets securely from Google Cloud Secret Manager with TTL caching."""

    def __init__(self, project_id: str | None = None, ttl_seconds: int = 300) -> None:
        self._project_id = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        self._ttl_seconds = ttl_seconds
        self._cache: dict[str, _CachedSecret] = {}
        self._client = None

    def _get_client(self):
        if self._client is None and secretmanager is not None and self._project_id:
            self._client = secretmanager.SecretManagerServiceClient()
        return self._client

    def get_secret(
        self,
        secret_id: str,
        *,
        env_fallback_var: str | None = None,
        version: str = "latest",
    ) -> str | None:
        """Fetch a secret payload from Secret Manager, falling back to an injected env var.

        Args:
            secret_id: Secret identifier inside Google Cloud Secret Manager.
            env_fallback_var: Optional environment variable name for local development.
            version: Secret version alias (defaults to 'latest').

        Returns:
            Resolved secret string, or None when unavailable.
        """
        now = time.monotonic()
        cached = self._cache.get(secret_id)
        if cached and cached.expires_at_monotonic > now:
            return cached.value

        client = self._get_client()
        if client is not None and self._project_id:
            resource_name = (
                f"projects/{self._project_id}/secrets/{secret_id}/versions/{version}"
            )
            try:
                response = client.access_secret_version(request={"name": resource_name})
                payload = response.payload.data.decode("utf-8").strip()
                if payload:
                    self._cache[secret_id] = _CachedSecret(
                        value=payload,
                        expires_at_monotonic=now + self._ttl_seconds,
                    )
                    return payload
            except Exception:
                # Fall through cleanly to local env var fallback when running offline/CI
                pass

        if env_fallback_var:
            fallback_val = os.environ.get(env_fallback_var, "").strip()
            if fallback_val:
                return fallback_val
        return None


def configure_runtime_environment() -> str:
    """Configure Vertex AI / Agent Runtime defaults without hardcoding credentials."""
    os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "TRUE")
    os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "us-central1")
    # Enable OpenTelemetry GenAI semantic conventions on managed Agent Runtime by default
    os.environ.setdefault("GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY", "true")
    os.environ.setdefault("OTEL_SEMCONV_STABILITY_OPT_IN", "gen_ai_latest_experimental")
    os.environ.setdefault(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "EVENT_ONLY"
    )
    return os.environ.get("GOOGLE_CLOUD_PROJECT", "")


default_secret_resolver = SecretManagerResolver()
