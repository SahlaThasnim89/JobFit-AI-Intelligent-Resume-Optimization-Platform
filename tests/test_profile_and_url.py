"""Offline tests: save profile once, then use only job_description or mocked job_url."""

from __future__ import annotations

from collections import Counter
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

import services.agent_graph as ag
import services.job_input as job_input
from routes.agent_routes import router as agent_router
from schemas.agent_schemas import (
    CandidateEvidence,
    CriticVerdict,
    ParsedJD,
    TailoredResumeOutput,
)
from utils import job_scraper

MOCK_JOB_URL = "https://example.com/jobs/backend-engineer"
MOCK_JOB_HTML = (
    "<html><body><main><h1>Backend Engineer</h1>"
    "<p>We are looking for a Backend Engineer with Python and PostgreSQL experience "
    "to build reliable APIs and own production services in a remote team.</p>"
    "</main></body></html>"
)


def _client() -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(agent_router)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def _jd(must: list[str]) -> ParsedJD:
    return ParsedJD(
        role_title="Backend Engineer",
        must_have_skills=must,
        nice_to_have_skills=[],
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
    jd: ParsedJD | None = None,
    evidence: CandidateEvidence | None = None,
    tailor: list[TailoredResumeOutput] | None = None,
    critic: list[CriticVerdict] | None = None,
) -> Counter[str]:
    calls: Counter[str] = Counter()
    tailor_items = list(tailor or [])
    critic_items = list(critic or [])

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
        if schema is ParsedJD:
            if jd is None:
                raise AssertionError("unexpected ParsedJD LLM call")
            return jd
        if schema is CandidateEvidence:
            if evidence is None:
                raise AssertionError("unexpected CandidateEvidence LLM call")
            return evidence
        if schema is TailoredResumeOutput:
            return tailor_items[min(calls[name] - 1, len(tailor_items) - 1)]
        if schema is CriticVerdict:
            return critic_items[min(calls[name] - 1, len(critic_items) - 1)]
        raise AssertionError(f"unexpected schema: {name}")

    monkeypatch.setattr(ag, "call_structured", fake_call_structured)
    return calls


async def test_save_profile_once_then_analyze_fit_with_job_description_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_llm(
        monkeypatch,
        jd=_jd(["Python", "PostgreSQL"]),
        evidence=_evidence(["Python", "PostgreSQL"]),
    )
    async with _client() as client:
        saved = await client.post(
            "/api/v2/profile",
            json={"resume_text": "Jane Doe resume", "verified_skills": ["Docker"]},
        )
        assert saved.status_code == 200
        assert saved.json()["evidence"]["verified_skills"] == [
            "Python",
            "PostgreSQL",
            "Docker",
        ]
        before = calls.copy()

        fit = await client.post(
            "/api/v2/analyze-fit",
            json={"job_description": "Backend Engineer. Must have Python and PostgreSQL."},
        )

    assert fit.status_code == 200
    data = fit.json()
    assert data["status"] == "completed"
    assert data["candidate_evidence"]["verified_skills"] == [
        "Python",
        "PostgreSQL",
        "Docker",
    ]
    assert data["gap_analysis"]["matched_items"] == ["Python", "PostgreSQL"]
    assert data["critical_gaps"] == []
    # Profile was parsed once at save time; analyze-fit reused the stored evidence.
    assert calls["CandidateEvidence"] == before["CandidateEvidence"] == 1
    assert calls["ParsedJD"] == before["ParsedJD"] + 1


async def test_analyze_fit_with_only_mocked_job_url_uses_saved_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_llm(monkeypatch, jd=_jd(["Python", "Kubernetes"]))
    fetched: list[str] = []

    async def fake_fetch(url: str) -> str:
        fetched.append(url)
        return MOCK_JOB_HTML

    async def fail_fallback(url: str) -> dict[str, str]:
        raise AssertionError("Playwright fallback should not be called")

    monkeypatch.setattr(job_input, "_httpx_get_text", fake_fetch)
    monkeypatch.setattr(job_scraper, "extract_job_from_url", fail_fallback)

    async with _client() as client:
        saved = await client.post(
            "/api/v2/profile",
            json={
                "verified_skills": ["Python", "PostgreSQL"],
                "roles": ["Backend Engineer at Acme (2021-2024)"],
                "metrics": ["Reduced latency by 40%"],
                "projects": [],
            },
        )
        assert saved.status_code == 200
        fit = await client.post("/api/v2/analyze-fit", json={"job_url": MOCK_JOB_URL})

    assert fit.status_code == 200
    data = fit.json()
    assert fetched == [MOCK_JOB_URL]
    assert data["candidate_evidence"]["verified_skills"] == ["Python", "PostgreSQL"]
    assert data["gap_analysis"]["matched_items"] == ["Python"]
    assert data["critical_gaps"] == ["Kubernetes"]
    assert calls["ParsedJD"] == 1
    assert calls["CandidateEvidence"] == 0


async def test_tailor_start_with_only_job_description_and_hitl_answers_persist_to_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_llm(
        monkeypatch,
        jd=_jd(["Python", "Kubernetes"]),
        tailor=[_tailored()],
        critic=[_passed()],
    )
    async with _client() as client:
        saved = await client.post(
            "/api/v2/profile",
            json={
                "verified_skills": ["Python"],
                "roles": ["Backend Engineer at Acme (2021-2024)"],
                "metrics": [],
                "projects": [],
            },
        )
        assert saved.status_code == 200

        start = await client.post(
            "/api/v2/tailor/start",
            json={"job_description": "Backend Engineer. Must have Python and Kubernetes."},
        )
        assert start.status_code == 200
        started = start.json()
        assert started["awaiting_clarification"] is True
        assert started["critical_gaps"] == ["Kubernetes"]

        resumed = await client.post(
            "/api/v2/tailor/resume",
            json={
                "thread_id": started["thread_id"],
                "clarification": {
                    "confirmed_skills": ["Kubernetes"],
                    "notes": ["Ran Kubernetes clusters at Acme"],
                },
            },
        )
        assert resumed.status_code == 200
        assert resumed.json()["status"] == "completed"

        profile = (await client.get("/api/v2/profile")).json()

    assert profile["evidence"]["verified_skills"] == ["Python", "Kubernetes"]
    assert (
        "Candidate confirmation: Ran Kubernetes clusters at Acme"
        in profile["evidence"]["projects"]
    )
    assert calls["ParsedJD"] == 1
    assert calls["CandidateEvidence"] == 0
    assert calls["TailoredResumeOutput"] == 1
    assert calls["CriticVerdict"] == 1


async def test_tailor_start_with_only_mocked_job_url_uses_saved_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_llm(
        monkeypatch,
        jd=_jd(["Python", "PostgreSQL"]),
        tailor=[_tailored()],
        critic=[_passed()],
    )
    fetched: list[str] = []

    async def fake_fetch(url: str) -> str:
        fetched.append(url)
        return MOCK_JOB_HTML

    monkeypatch.setattr(job_input, "_httpx_get_text", fake_fetch)

    async with _client() as client:
        saved = await client.post(
            "/api/v2/profile",
            json={
                "verified_skills": ["Python", "PostgreSQL"],
                "roles": ["Backend Engineer at Acme (2021-2024)"],
                "metrics": ["Reduced latency by 40%"],
                "projects": [],
            },
        )
        assert saved.status_code == 200
        start = await client.post("/api/v2/tailor/start", json={"job_url": MOCK_JOB_URL})

    assert start.status_code == 200
    data = start.json()
    assert data["status"] == "completed"
    assert data["awaiting_clarification"] is False
    assert data["tailored_resume"]["summary"]
    assert data["critic_verdict"]["passed"] is True
    assert fetched == [MOCK_JOB_URL]
    assert calls["ParsedJD"] == 1
    assert calls["CandidateEvidence"] == 0
