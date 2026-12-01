"""Automated Verification Suite for the Enterprise IT Operations Multi-Agent System.

Validates:
1. PII redaction across SSNs, payment cards, emails, phone numbers, and credentials.
2. Structured JSON logging and explicit INTENT vs. OUTCOME audit event capture.
3. Secret Manager fallback resolution without hardcoded secrets.
4. Golden `adk eval` dataset and LLM-as-a-Judge configuration validity.
5. AST & code hygiene (comprehensive tool docstrings, zero `print()` calls in `app/`,
   zero hardcoded credentials or private internal URLs).
6. Full Pydantic schema, guided error, and 2-pass HITL tool behavior (when ADK/Pydantic installed).
"""

from __future__ import annotations

import ast
import io
import json
import logging
import os
import re
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.observability import (
    JsonStructuredFormatter,
    get_structured_logger,
    log_tool_intent,
    log_tool_outcome,
)
from app.pii_scrubber import PIIRedactor
from app.secrets import SecretManagerResolver

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestAgentOpsEngineeringPillars(unittest.TestCase):
    """Tests core AgentOps security, observability, evaluation, and tool contracts."""

    def test_pii_redactor_scrubs_sensitive_identifiers(self) -> None:
        redactor = PIIRedactor(project_id="", enable_cloud_dlp=False)
        raw_payload = {
            "note": (
                "Employee SSN 123-45-6789 called from 415-555-0199 "
                "using email jane.doe@example.org and card 4111 2222 3333 4444."
            ),
            "auth": "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
        }
        scrubbed = redactor.scrub_payload(raw_payload)
        self.assertNotIn("123-45-6789", scrubbed["note"])
        self.assertNotIn("415-555-0199", scrubbed["note"])
        self.assertNotIn("jane.doe@example.org", scrubbed["note"])
        self.assertNotIn("4111 2222 3333 4444", scrubbed["note"])
        self.assertIn("[REDACTED_SSN]", scrubbed["note"])
        self.assertIn("[REDACTED_PHONE]", scrubbed["note"])
        self.assertIn("[REDACTED_EMAIL]", scrubbed["note"])
        self.assertIn("[REDACTED_PAYMENT_CARD]", scrubbed["note"])
        self.assertIn("[REDACTED_CREDENTIAL]", scrubbed["auth"])

    def test_structured_json_intent_and_outcome_logging_with_pii_scrubbing(self) -> None:
        stream = io.StringIO()
        logger = get_structured_logger("enterprise_it_ops_agent")
        original_handlers = list(logger.handlers)
        try:
            capture_handler = logging.StreamHandler(stream=stream)
            capture_handler.setFormatter(JsonStructuredFormatter())
            logger.handlers = [capture_handler]

            log_tool_intent(
                tool_name="create_priority_incident_ticket",
                args={"requester_id": "bob@example.com", "asset_id": "LAPTOP-202"},
                session_id="sess-001",
            )
            log_tool_outcome(
                tool_name="create_priority_incident_ticket",
                outcome_status="created",
                result_summary={"ticket_id": "INC-1234ABCD"},
                latency_ms=42.5,
                session_id="sess-001",
            )
        finally:
            logger.handlers = original_handlers

        lines = [json.loads(line) for line in stream.getvalue().strip().splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["audit_phase"], "INTENT")
        self.assertEqual(lines[0]["intended_args"]["requester_id"], "[REDACTED_EMAIL]")
        self.assertEqual(lines[1]["audit_phase"], "OUTCOME")
        self.assertEqual(lines[1]["outcome_status"], "created")
        self.assertAlmostEqual(lines[1]["latency_ms"], 42.5)

    def test_secret_manager_resolver_uses_env_fallback_without_hardcoding(self) -> None:
        os.environ["TEST_WEBHOOK_FALLBACK_SECRET"] = "synthetic-test-token"
        try:
            resolver = SecretManagerResolver(project_id="")
            resolved = resolver.get_secret(
                "nonexistent-secret", env_fallback_var="TEST_WEBHOOK_FALLBACK_SECRET"
            )
            self.assertEqual(resolved, "synthetic-test-token")
        finally:
            os.environ.pop("TEST_WEBHOOK_FALLBACK_SECRET", None)

    def test_eval_suite_and_judge_config_schemas_are_valid(self) -> None:
        eval_set = json.loads(
            (REPO_ROOT / "eval" / "it_ops_eval_set.test.json").read_text(encoding="utf-8")
        )
        eval_cfg = json.loads(
            (REPO_ROOT / "eval" / "eval_config.json").read_text(encoding="utf-8")
        )

        self.assertGreaterEqual(len(eval_set["eval_cases"]), 4)
        judge_cfg = eval_cfg["criteria"]["rubric_based_final_response_quality_v1"]
        self.assertEqual(
            judge_cfg["judge_model_options"]["judge_model"], "gemini-2.5-flash"
        )
        self.assertGreaterEqual(len(judge_cfg["rubrics"]), 2)

    def test_codebase_ast_docstrings_no_prints_and_clean_room_hygiene(self) -> None:
        forbidden_internal_re = re.compile(
            r"(?:\.corp\.google\.com|\bgo/[a-zA-Z0-9_-]+|AIza[0-9A-Za-z\-_]{25,})"
        )
        app_py_files = sorted((REPO_ROOT / "app").glob("*.py"))
        self.assertGreaterEqual(len(app_py_files), 8)

        for py_path in app_py_files:
            source = py_path.read_text(encoding="utf-8")
            self.assertIsNone(
                forbidden_internal_re.search(source),
                f"Clean-room check failed in {py_path.name}",
            )
            tree = ast.parse(source, filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    self.assertNotEqual(
                        node.func.id,
                        "print",
                        f"Unstructured print() found in {py_path.name}; use structured JSON logger.",
                    )

        # Verify every public tool in app/tools.py has a comprehensive docstring
        tools_tree = ast.parse(
            (REPO_ROOT / "app" / "tools.py").read_text(encoding="utf-8")
        )
        tool_funcs = [
            n
            for n in tools_tree.body
            if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")
        ]
        self.assertEqual(len(tool_funcs), 5)
        for fn in tool_funcs:
            doc = ast.get_docstring(fn) or ""
            self.assertIn("Args:", doc, f"Tool {fn.name} missing Args docstring block")
            self.assertIn("Returns:", doc, f"Tool {fn.name} missing Returns docstring block")
            self.assertNotIn(
                "tool_context:",
                doc,
                f"Tool {fn.name} must omit tool_context from docstring Args to protect OpenAPI schema",
            )

    def test_tools_guided_errors_and_two_pass_hitl_when_adk_installed(self) -> None:
        try:
            from app.tools import (
                lookup_corporate_device_warranty,
                request_hardware_replacement_approval,
            )
        except ImportError:
            self.skipTest("google-adk / pydantic not installed in bare system Python")

        # 1. Guided error on malformed asset ID (no crash!)
        bad_res = lookup_corporate_device_warranty("bad_id")
        self.assertEqual(bad_res["status"], "error")
        self.assertEqual(bad_res["error_code"], "INVALID_ASSET_ID_FORMAT")
        self.assertIn("recovery_instruction", bad_res)

        # 2. Valid asset lookup
        ok_res = lookup_corporate_device_warranty("LAPTOP-202")
        self.assertEqual(ok_res["status"], "success")
        self.assertEqual(ok_res["warranty_status"], "Expired")

        # 3. 2-Pass HITL confirmation flow for high-cost replacement (> $1,000 USD)
        confirmations_requested: list[dict[str, object]] = []
        pass1_ctx = SimpleNamespace(
            tool_confirmation=None,
            state={},
            session=SimpleNamespace(id="hitl-sess"),
            request_confirmation=lambda **kwargs: confirmations_requested.append(kwargs),
        )
        pass1 = request_hardware_replacement_approval(
            asset_id="LAPTOP-202",
            replacement_model="Workstation Pro 16",
            estimated_cost_usd=2400.0,
            justification="Motherboard failure on out-of-warranty workstation.",
            tool_context=pass1_ctx,  # type: ignore[arg-type]
        )
        self.assertEqual(pass1["status"], "pending_human_approval")
        self.assertEqual(len(confirmations_requested), 1)

        pass2_ctx = SimpleNamespace(
            tool_confirmation=SimpleNamespace(confirmed=True),
            state={},
            session=SimpleNamespace(id="hitl-sess"),
        )
        pass2 = request_hardware_replacement_approval(
            asset_id="LAPTOP-202",
            replacement_model="Workstation Pro 16",
            estimated_cost_usd=2400.0,
            justification="Motherboard failure on out-of-warranty workstation.",
            tool_context=pass2_ctx,  # type: ignore[arg-type]
        )
        self.assertEqual(pass2["status"], "approved")
        self.assertEqual(pass2["approval_mode"], "human_manager_confirmed")


if __name__ == "__main__":
    unittest.main()
