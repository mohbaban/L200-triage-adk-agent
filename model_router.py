"""Strategic Model Routing across Gemini 2.5 Flash and Gemini 2.5 Pro with Retry Resilience.

Routes latency-sensitive triage, tool lookup, and compliance verification tasks to
`gemini-2.5-flash` while directing multi-source root-cause synthesis and remediation
planning to `gemini-2.5-pro`.
"""

from __future__ import annotations

import os
from typing import Literal

from google.adk.models import Gemini
from google.genai import types

ModelTaskTier = Literal["fast_triage_and_tools", "complex_remediation_planning"]

DEFAULT_RETRY_OPTIONS = types.HttpRetryOptions(
    attempts=5,
    exp_base=2,
    initial_delay=1.0,
    http_status_codes=[429, 500, 503, 504],
)


def select_model_id_for_tier(tier: ModelTaskTier) -> str:
    """Return the target Gemini model identifier for the given cognitive workload tier."""
    if tier == "complex_remediation_planning":
        return os.environ.get("REASONING_MODEL_ID", "gemini-2.5-pro")
    return os.environ.get("FAST_MODEL_ID", "gemini-2.5-flash")


def get_routed_gemini_model(tier: ModelTaskTier) -> Gemini:
    """Instantiate an ADK `Gemini` model configured with tier routing and HTTP 429 backoff."""
    return Gemini(
        model=select_model_id_for_tier(tier),
        retry_options=DEFAULT_RETRY_OPTIONS,
    )
