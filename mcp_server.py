"""MCP server exposing JobFit-AI tools to Claude Code, Cursor, and ZCode.

Run over stdio (default):
    uv run python mcp_server.py

Override the transport with ``MCP_TRANSPORT=sse`` or
``MCP_TRANSPORT=streamable-http``.
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

from services import agent_graph as agent

load_dotenv()

mcp = MCPServer(
    name="jobfit-ai",
    instructions=(
        "JobFit-AI analyzes resume-to-job fit and produces grounded, claim-checked resume "
        "content. When tailor_resume_grounded returns status 'awaiting_clarification', ask "
        "the user the returned questions and call the tool again with the same thread_id "
        "plus clarification and/or confirmed_skills."
    ),
)


@mcp.tool()
async def analyze_job_fit(job_description: str, resume_text: str) -> dict[str, Any]:
    """Analyze how well a resume fits a job description.

    Returns deterministic keyword and semantic match scores, matched/missing skills,
    critical must-have gaps, clarifying questions, and structured JD/resume evidence.
    """
    return await agent.analyze_job_fit(job_description, resume_text)


@mcp.tool()
async def tailor_resume_grounded(
    job_description: str = "",
    resume_text: str = "",
    thread_id: str | None = None,
    clarification: str | None = None,
    confirmed_skills: list[str] | None = None,
) -> dict[str, Any]:
    """Create a grounded, claim-checked tailored resume for a job description.

    Step 1: call with job_description + resume_text (and optional thread_id). If must-have
    skills lack evidence, the result has status 'awaiting_clarification' with questions.
    Step 2: ask the user, then call again with the same thread_id and either clarification
    (free text, e.g. 'I used Kubernetes at Acme for 2 years' or 'skip') and/or
    confirmed_skills (skills the user says they have). Returns tailored summary, bullets,
    ATS keywords, scores, and the critic verdict.
    """
    resuming = clarification is not None or confirmed_skills is not None
    if resuming:
        if not thread_id:
            raise ValueError(
                "thread_id is required when clarification or confirmed_skills is provided"
            )
        snapshot = await agent.get_thread_snapshot(thread_id)
        if not snapshot["exists"]:
            raise ValueError(f"No session found for thread_id '{thread_id}'")
        if not snapshot["awaiting_clarification"]:
            raise ValueError(f"Thread '{thread_id}' is not awaiting clarification")
        payload: Any
        if confirmed_skills is not None:
            notes = (
                [clarification]
                if isinstance(clarification, str) and clarification.strip()
                else []
            )
            payload = {"confirmed_skills": confirmed_skills, "notes": notes}
        else:
            payload = clarification
        return await agent.resume_agent_with_clarification(thread_id, payload)

    if not (job_description or "").strip() or not (resume_text or "").strip():
        raise ValueError("job_description and resume_text are required to start a run")
    return await agent.run_resume_agent(job_description, resume_text, thread_id=thread_id)


def main() -> None:
    transport = (os.getenv("MCP_TRANSPORT") or "stdio").strip() or "stdio"
    mcp.run(transport=transport)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
