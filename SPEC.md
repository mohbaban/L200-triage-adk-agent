# Specification: Enterprise IT Asset & Incident Operations Agent
# 1. Problem Statement & Objective
Enterprise IT support desks lose hours triaging repetitive hardware warranty checks, searching scattered remediation runbooks, filing improperly scoped incident tickets, and escalating high-cost laptop/server replacements without consistent financial controls or PII hygiene.
Solution: enterprise-it-ops-agent is a Spec-Driven, multi-agent operations system built on Google Agent Development Kit (ADK) that automates hardware diagnostics, runbook retrieval, ticket creation, and Human-in-the-Loop (HITL) financial approvals (> $1,000 USD) with full OpenTelemetry tracing, PII redaction, context compaction, async Memory Bank consolidation, and automated adk eval quality gates.

# 2. Multi-Agent Architecture Contract
1. EnterpriseITOpsCoordinator (LlmAgent — gemini-2.5-flash):
   Enforces the constitutional system prompt, screens inputs via before_model_callback (prompt-injection check + PII redaction), recalls cross-session user preferences via PreloadMemoryTool(), and delegates complex diagnostics to ResolutionAndPlanningPipeline (AgentTool) or executes transactional/HITL tools.
2. DiagnosticDiscoverySquad (ParallelAgent):
   Runs DeviceAssetSpecialist (output_key="asset_diagnostics", gemini-2.5-flash) and RunbookKnowledgeSpecialist (output_key="runbook_guidance", gemini-2.5-flash) concurrently to minimize wall-clock latency.
3. SeniorRemediationPlanner (LlmAgent — gemini-2.5-pro):
   Synthesizes {asset_diagnostics} and {runbook_guidance} into a structured root-cause remediation plan (output_key="remediation_plan").
4. ComplianceSelfEvalLoop (LoopAgent, max_iterations=2):
   ComplianceAuditorAgent (gemini-2.5-flash) verifies that {remediation_plan} contains zero leaked PII, respects warranty/cost thresholds, and calls exit_compliance_review_loop (tool_context.actions.escalate = True) once compliant.

# 3. Non-Functional & Governance Requirements
Strict Tool Contracts: Pydantic v2 input/output models (extra="forbid") + actionable GuidedToolError recovery payloads (zero unhandled tool crashes).
HITL Financial Gate: Any hardware replacement over $1,000.00 USD pauses via tool_context.request_confirmation() (ResumabilityConfig(is_resumable=True)) and only completes upon explicit human confirmation.
Context & Memory Lifecycle: EventsCompactionConfig(compaction_interval=3, overlap_size=1) + ContextFilterPlugin(num_invocations_to_keep=10) + ContextCacheConfig + non-blocking asyncio.create_task Memory Bank consolidation (after_agent_callback).
Zero-Trust Security & Observability: Secret Manager secret resolution, Cloud DLP + regex PII scrubbing across prompts/logs/memories, structured JSON Intent-vs-Outcome audit logs, and OpenTelemetry spans exported to Cloud Trace.
