"""Tests for the /api/v2 routes and the MCP server tools (no network LLM calls)."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

import mcp_server
import services.agent_graph as ag
from routes.agent_routes import router as agent_router
from schemas.agent_schemas import (
    CandidateEvidence,
    CriticVerdict,
    ParsedJD,
    TailoredResumeOutput,
)


def _make_app() -> FastAPI:
    app = FastAPI()
    app.include_router(agent_router)
    return app


def _client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def _jd(must: list[str], nice: list[str] | None = None) -> ParsedJD:
    return ParsedJD(
        role_title="Backend Engineer",
        must_have_skills=must,
        nice_to_have_skills=nice or [],
        experience_years="3+ years",
        location_constraints=["Remote"],
    )


def _evidence(skills: list[str]) -> CandidateEvidence:
    return CandidateEvidence(
        verified_skills=skills,
        roles=["Backend Engineer at Acme (2021-2024)"],
        metrics=["Reduced latency by 40%"],
        projects=[],
    )


def _tailored() -> TailoredResumeOutput:
    return TailoredResumeOutput(
        summary="Backend engineer focused on reliable Python services.",
        tailored_bullets=["Built Python services at Acme."],
        ats_keywords_added=["Python"],
    )


def _passed() -> CriticVerdict:
    return CriticVerdict(passed=True, fabricated_claims=[], feedback="All claims grounded.")


def _fake_llm(
    monkeypatch: pytest.MonkeyPatch,
    *,
    jd: ParsedJD,
    evidence: CandidateEvidence,
    tailor: list[TailoredResumeOutput],
    critic: list[CriticVerdict],
) -> Counter[str]:
    calls: Counter[str] = Counter()
    prompts: dict[str, list[str]] = defaultdict(list)

    async def fake_call_structured(
        schema: type[Any],
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        span_name: str = "llm_call",
    ) -> Any:
        name = schema.__name__
        calls[name] += 1
        prompts[name].append(user)
        if schema is ParsedJD:
            return jd
        if schema is CandidateEvidence:
            return evidence
        if schema is TailoredResumeOutput:
            return tailor[min(calls[name] - 1, len(tailor) - 1)]
        if schema is CriticVerdict:
            return critic[min(calls[name] - 1, len(critic) - 1)]
        raise AssertionError(f"unexpected schema: {name}")

    monkeypatch.setattr(ag, "call_structured", fake_call_structured)
    return calls


async def test_analyze_fit_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_llm(
        monkeypatch,
        jd=_jd(["Python", "Kubernetes"], ["AWS"]),
        evidence=_evidence(["Python"]),
        tailor=[_tailored()],
        critic=[_passed()],
    )

    async with _client(_make_app()) as client:
        resp = await client.post(
            "/api/v2/analyze-fit",
            json={"job_description": "JD text", "resume_text": "RESUME text"},
        )
        whitespace = await client.post(
            "/api/v2/analyze-fit",
            json={"job_description": "   ", "resume_text": "RESUME text"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert data["parsed_jd"]["role_title"] == "Backend Engineer"
    assert data["candidate_evidence"]["verified_skills"] == ["Python"]
    assert data["gap_analysis"]["matched_items"] == ["Python"]
    assert data["gap_analysis"]["missing_items"] == ["Kubernetes", "AWS"]
    assert data["critical_gaps"] == ["Kubernetes"]
    assert data["match_score"] == data["gap_analysis"]["match_score"]
    assert len(data["gap_analysis"]["clarifying_questions"]) == 1
    assert calls["TailoredResumeOutput"] == 0
    assert calls["CriticVerdict"] == 0

    assert whitespace.status_code == 422


async def test_tailor_start_resume_and_conflicts(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_llm(
        monkeypatch,
        jd=_jd(["Python", "Kubernetes"]),
        evidence=_evidence(["Python"]),
        tailor=[_tailored()],
        critic=[_passed()],
    )

    async with _client(_make_app()) as client:
        missing = await client.post(
            "/api/v2/tailor/resume",
            json={"thread_id": "unknown-thread", "clarification": "skip"},
        )
        assert missing.status_code == 404

        start = await client.post(
            "/api/v2/tailor/start",
            json={"job_description": "JD text", "resume_text": "RESUME text"},
        )
        assert start.status_code == 200
        started = start.json()
        assert started["awaiting_clarification"] is True
        assert started["critical_gaps"] == ["Kubernetes"]
        thread_id = started["thread_id"]
        assert thread_id

        no_answers = await client.post(
            "/api/v2/tailor/resume", json={"thread_id": thread_id}
        )
        assert no_answers.status_code == 422

        # "answers" is accepted as an alias for "clarification".
        resumed = await client.post(
            "/api/v2/tailor/resume",
            json={
                "thread_id": thread_id,
                "answers": {
                    "confirmed_skills": ["Kubernetes"],
                    "notes": ["Used Kubernetes at Acme"],
                },
            },
        )
        assert resumed.status_code == 200
        completed = resumed.json()
        assert completed["status"] == "completed"
        assert completed["awaiting_clarification"] is False
        assert "Kubernetes" in completed["candidate_evidence"]["verified_skills"]
        assert completed["critic_verdict"]["passed"] is True
        assert completed["tailored_resume"]["summary"]

        conflict = await client.post(
            "/api/v2/tailor/resume",
            json={"thread_id": thread_id, "clarification": "skip"},
        )
        assert conflict.status_code == 409

    assert calls["ParsedJD"] == 1
    assert calls["CandidateEvidence"] == 1
    assert calls["TailoredResumeOutput"] == 1
    assert calls["CriticVerdict"] == 1


async def test_tailor_start_validation_and_llm_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_app()
    async with _client(app) as client:
        bad_request = await client.post(
            "/api/v2/tailor/start", json={"job_description": "JD only"}
        )
    assert bad_request.status_code == 422

    async def failing_agent(*args: Any, **kwargs: Any) -> Any:
        raise ag.AgentLLMError("no provider configured")

    monkeypatch.setattr(ag, "run_resume_agent", failing_agent)
    async with _client(app) as client:
        resp = await client.post(
            "/api/v2/tailor/start",
            json={"job_description": "JD text", "resume_text": "RESUME text"},
        )
    assert resp.status_code == 503
    assert "LLM service unavailable" in resp.json()["detail"]


async def test_mcp_tools_registered_and_callable(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_llm(
        monkeypatch,
        jd=_jd(["Python", "Kubernetes"]),
        evidence=_evidence(["Python"]),
        tailor=[_tailored()],
        critic=[_passed()],
    )

    tools = await mcp_server.mcp.list_tools()
    names = {tool.name for tool in tools}
    assert {"analyze_job_fit", "tailor_resume_grounded"} <= names

    fit = await mcp_server.analyze_job_fit("JD text", "RESUME text")
    assert fit["status"] == "completed"
    assert fit["critical_gaps"] == ["Kubernetes"]

    dispatched = await mcp_server.mcp.call_tool(
        "analyze_job_fit", {"job_description": "JD text", "resume_text": "RESUME text"}
    )
    assert dispatched.is_error is False
    assert dispatched.structured_content["critical_gaps"] == ["Kubernetes"]


async def test_mcp_tailor_resume_grounded_two_step(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_llm(
        monkeypatch,
        jd=_jd(["Python", "Kubernetes"]),
        evidence=_evidence(["Python"]),
        tailor=[_tailored()],
        critic=[_passed()],
    )

    first = await mcp_server.tailor_resume_grounded(
        job_description="JD text", resume_text="RESUME text"
    )
    assert first["awaiting_clarification"] is True
    thread_id = first["thread_id"]
    assert thread_id

    resumed = await mcp_server.tailor_resume_grounded(
        thread_id=thread_id,
        confirmed_skills=["Kubernetes"],
        clarification="Used Kubernetes at Acme",
    )
    assert resumed["status"] == "completed"
    assert "Kubernetes" in resumed["candidate_evidence"]["verified_skills"]
    assert resumed["critic_verdict"]["passed"] is True

    with pytest.raises(ValueError, match="thread_id is required"):
        await mcp_server.tailor_resume_grounded(clarification="skip")
