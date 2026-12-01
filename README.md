# IT Asset & Incident Triage Agent (google-adk)
A multi-agent IT operations assistant built with the Google Agent Development Kit (google-adk) to streamline hardware warranty lookups, troubleshooting runbook searches, incident ticket filing, and manager-approved hardware replacements.

#Overview
Support teams often lose time switching between asset inventory tables, internal runbooks, and ticketing queues while enforcing replacement cost limits (> $1,000 USD) and PII redaction rules.
This project coordinates specialized ADK sub-agents to automate triage while keeping high-cost procurement gated behind Human-in-the-Loop confirmation:
1. enterprise_it_ops_coordinator (LlmAgent): Entrypoint coordinator with constitutional system instructions, prompt-injection & PII callbacks, PreloadMemoryTool(), incident creation, and replacement requests.
2. diagnostic_and_remediation_pipeline (SequentialAgent):
A. diagnostic_discovery_squad (ParallelAgent): Runs device_asset_specialist and runbook_knowledge_specialist concurrently.
B. remediation_planner (LlmAgent): Combines {asset_diagnostics} and {runbook_guidance} into an actionable resolution plan.
C. compliance_self_eval_loop (LoopAgent): Verifies PII safety and replacement threshold rules before returning the final plan.

# Key Capabilities
1. Typed Tool Schemas & Guided Recovery: Strict Pydantic v2 input/output models (schemas.py) and structured recovery hints (tools.py) instead of unhandled crashes.
2. Sessions, Compaction & Async Memory: Persistent session storage (DatabaseSessionService / VertexAiSessionService), EventsCompactionConfig + ContextFilterPlugin, Cloud Firestore + Vertex AI Search knowledge retrieval, and non-blocking asyncio.create_task Memory Bank consolidation (memory_and_storage.py).
3. Guardrails & 2-Pass HITL Confirmation: Pre-LLM prompt-injection screening (guardrails.py) and tool_context.request_confirmation() pauses for hardware replacements exceeding $1,000 USD (HITL_workflow.py).
4. Observability, PII Scrubbing & Secrets: Structured JSON INTENT / OUTCOME logs, OpenTelemetry Cloud Trace spans (observability.py), Cloud DLP + regex PII scrubbing (PII_scruber.py), and Google Cloud Secret Manager resolution (security.py).

# Local Setup & Interactive Run
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
cp env.example .env
# Edit .env with your GOOGLE_CLOUD_PROJECT (or GEMINI_API_KEY)
adk web .

# Example Prompts
"Check the warranty status of LAPTOP-202 and look up the battery swelling runbook."

"File a P2 incident ticket for alice.chen on LAPTOP-202 because the display failed during boot."

"Submit a replacement order for LAPTOP-202 with a Workstation Pro 16 costing $2,400 USD." (Triggers Human-in-the-Loop approval pause)
