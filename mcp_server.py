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
from services import profile_service
from services.job_input import resolve_job_description

load_dotenv()

mcp = MCPServer(
    name="jobfit-ai",
    instructions=(
        "JobFit-AI analyzes resume-to-job fit and produces grounded, claim-checked resume "
        "content. The Master Candidate Profile can be stored once and reused by omitting "
        "resume_text. When tailor_resume_grounded returns status 'awaiting_clarification', "
        "ask the user the returned questions and call the tool again with the same "
        "thread_id plus clarification and/or confirmed_skills."
    ),
)


@mcp.tool()
async def analyze_job_fit(
    job_description: str = "",
    resume_text: str = "",
    job_url: str | None = None,
) -> dict[str, Any]:
    """Analyze how well a resume fits a job description or job URL.

    Provide either job_description text or a job_url (not both); job_url uses fast
    httpx extraction with a Playwright fallback. Omit resume_text to use the stored
    Master Candidate Profile. Returns deterministic keyword and semantic match
    scores, matched/missing skills, critical must-have gaps, clarifying questions,
    and structured JD/resume evidence.
    """
    resolved_job = await resolve_job_description(job_description, job_url)
    text, evidence = await profile_service.resolve_candidate_input(resume_text)
    return await agent.analyze_job_fit(
        resolved_job,
        text,
        candidate_evidence=evidence,
    )


@mcp.tool()
async def tailor_resume_grounded(
    job_description: str = "",
    resume_text: str = "",
    thread_id: str | None = None,
    clarification: str | None = None,
    confirmed_skills: list[str] | None = None,
    job_url: str | None = None,
    save_to_profile: bool = True,
) -> dict[str, Any]:
    """Create a grounded, claim-checked tailored resume for a job description or URL.

    Step 1: call with job_description or job_url (not both; URL uses fast httpx
    extraction with a Playwright fallback), and optional resume_text / thread_id.
    Omit resume_text to use the stored Master Candidate Profile. If must-have skills lack
    evidence, the result has status 'awaiting_clarification' with questions.
    Step 2: ask the user, then call again with the same thread_id and either clarification
    (free text, e.g. 'I used Kubernetes at Acme for 2 years' or 'skip') and/or
    confirmed_skills (skills the user says they have). With save_to_profile=True the
    confirmed evidence is merged back into the stored profile. Returns tailored summary,
    bullets, ATS keywords, scores, and the critic verdict.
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
        result = await agent.resume_agent_with_clarification(thread_id, payload)
        if save_to_profile and result.get("candidate_evidence"):
            await profile_service.merge_evidence_into_profile(
                result["candidate_evidence"]
            )
        return result

    resolved_job = await resolve_job_description(job_description, job_url)
    text, evidence = await profile_service.resolve_candidate_input(resume_text)
    return await agent.run_resume_agent(
        resolved_job,
        text,
        candidate_evidence=evidence,
        thread_id=thread_id,
    )


def main() -> None:
    transport = (os.getenv("MCP_TRANSPORT") or "stdio").strip() or "stdio"
    mcp.run(transport=transport)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
