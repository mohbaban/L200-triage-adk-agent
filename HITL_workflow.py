"""2-Pass Human-in-the-Loop (HITL) Resumable Runner Helper.

Demonstrates how client applications detect ADK's `adk_request_confirmation` pause event
on Pass 1 and resume the exact paused workflow on Pass 2 using the saved `invocation_id`.
"""

from __future__ import annotations

from typing import Any

from google.genai import types


async def execute_resumable_turn_with_hitl(
    runner: Any,
    *,
    user_id: str,
    session_id: str,
    prompt: str,
    human_approved: bool = True,
) -> list[Any]:
    """Run a user prompt and automatically complete a 2-pass HITL confirmation if triggered."""
    collected_events: list[Any] = []
    paused_invocation_id: str | None = None
    confirmation_call_id: str | None = None

    initial_msg = types.Content(
        role="user", parts=[types.Part.from_text(text=prompt)]
    )

    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=initial_msg
    ):
        collected_events.append(event)
        content = getattr(event, "content", None)
        for part in getattr(content, "parts", None) or []:
            fn_call = getattr(part, "function_call", None)
            if fn_call and getattr(fn_call, "name", "") == "adk_request_confirmation":
                paused_invocation_id = getattr(event, "invocation_id", None)
                confirmation_call_id = getattr(fn_call, "id", None)

    if paused_invocation_id and confirmation_call_id:
        resume_msg = types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=confirmation_call_id,
                        name="adk_request_confirmation",
                        response={"confirmed": human_approved},
                    )
                )
            ],
        )
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            invocation_id=paused_invocation_id,
            new_message=resume_msg,
        ):
            collected_events.append(event)

    return collected_events
