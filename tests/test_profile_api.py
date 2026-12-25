"""Tests for the Master Candidate Profile, profile fallback, URL input, and save_to_profile."""

from __future__ import annotations

from collections import Counter
from io import BytesIO
from typing import Any

import httpx
import pytest
from docx import Document
from fastapi import FastAPI
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import services.agent_graph as ag
from routes.agent_routes import router as agent_router
from schemas.agent_schemas import (
    CandidateEvidence,
    CriticVerdict,
    ParsedJD,
    TailoredResumeOutput,
)
from utils import job_scraper


def _client() -> httpx.AsyncClient:
    app = FastAPI()
    app.include_router(agent_router)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def _jd(must: list[str], nice: list[str] | None = None) -> ParsedJD:
    return ParsedJD(
        role_title="Backend Engineer",
        must_have_skills=must,
        nice_to_have_skills=nice or [],
        experience_years="3+ years",
        location_constraints=["Remote"],
    )


def _evidence(
    skills: list[str],
    *,
    roles: list[str] | None = None,
    metrics: list[str] | None = None,
    projects: list[str] | None = None,
) -> CandidateEvidence:
    return CandidateEvidence(
        verified_skills=skills,
        roles=roles if roles is not None else ["Backend Engineer at Acme (2021-2024)"],
        metrics=metrics if metrics is not None else ["Reduced latency by 40%"],
        projects=projects if projects is not None else [],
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


def _make_pdf_bytes(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=400, height=200)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_docx_bytes() -> bytes:
    document = Document()
    document.add_paragraph("Backend Engineer at Acme (2021-2024)")
    document.add_paragraph("Built Python APIs with PostgreSQL")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Reduced latency by 40%"
    table.rows[0].cells[1].text = "Docker"
    buf = BytesIO()
    document.save(buf)
    return buf.getvalue()


async def test_get_profile_404_before_creation() -> None:
    async with _client() as client:
        resp = await client.get("/api/v2/profile")
    assert resp.status_code == 404
    assert "not been created" in resp.json()["detail"]


async def test_post_profile_manual_only_and_merge_update() -> None:
    async with _client() as client:
        empty = await client.post("/api/v2/profile", json={})
        assert empty.status_code == 422

        first = await client.post(
            "/api/v2/profile",
            json={
                "verified_skills": ["Python", "PostgreSQL"],
                "roles": ["Backend Engineer at Acme (2021-2024)"],
                "metrics": ["Reduced latency by 40%"],
                "projects": [],
            },
        )
        assert first.status_code == 200
        data = first.json()
        assert data["profile_id"] == "default"
        assert data["raw_resume_text"] == ""
        assert data["evidence"]["verified_skills"] == ["Python", "PostgreSQL"]
        assert data["evidence"] == data["evidence_json"]
        assert data["updated_at"]

        second = await client.post(
            "/api/v2/profile",
            json={
                "verified_skills": ["Kubernetes"],
                "metrics": ["Mentored 3 engineers"],
            },
        )
        assert second.status_code == 200
        updated = second.json()
        assert updated["evidence"]["verified_skills"] == [
            "Python",
            "PostgreSQL",
            "Kubernetes",
        ]
        assert updated["evidence"]["metrics"] == [
            "Reduced latency by 40%",
            "Mentored 3 engineers",
        ]
        assert updated["evidence"]["roles"] == ["Backend Engineer at Acme (2021-2024)"]

        fetched = await client.get("/api/v2/profile")
        assert fetched.status_code == 200
        assert fetched.json()["evidence"] == updated["evidence"]


async def test_post_profile_resume_text_parses_and_merges_manual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_llm(
        monkeypatch,
        evidence=_evidence(
            ["Python"],
            roles=["Backend Engineer at Acme"],
            metrics=["Cut latency by 40%"],
            projects=[],
        ),
    )
    async with _client() as client:
        resp = await client.post(
            "/api/v2/profile",
            json={
                "resume_text": "MY RESUME TEXT",
                "verified_skills": ["Kubernetes"],
                "projects": ["Portfolio API"],
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["raw_resume_text"] == "MY RESUME TEXT"
    assert data["evidence"]["verified_skills"] == ["Python", "Kubernetes"]
    assert data["evidence"]["projects"] == ["Portfolio API"]
    assert data["evidence"]["metrics"] == ["Cut latency by 40%"]
    assert calls["CandidateEvidence"] == 1
    assert calls["ParsedJD"] == 0


async def test_upload_txt_resume_parses_and_saves(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_llm(monkeypatch, evidence=_evidence(["Python", "PostgreSQL"]))
    text = "Jane Doe\nBackend Engineer at Acme\nPython and PostgreSQL"
    async with _client() as client:
        resp = await client.post(
            "/api/v2/profile/upload",
            files={"file": ("resume.txt", text.encode(), "text/plain")},
        )
        fetched = await client.get("/api/v2/profile")
    assert resp.status_code == 200
    data = resp.json()
    assert data["raw_resume_text"] == text
    assert data["evidence_json"]["verified_skills"] == ["Python", "PostgreSQL"]
    assert fetched.status_code == 200
    assert fetched.json()["evidence"] == data["evidence"]
    assert calls["CandidateEvidence"] == 1
    assert calls["ParsedJD"] == 0


async def test_upload_docx_extracts_paragraphs_and_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_llm(monkeypatch, evidence=_evidence(["Python"]))
    async with _client() as client:
        resp = await client.post(
            "/api/v2/profile/upload",
            files={
                "file": (
                    "resume.docx",
                    _make_docx_bytes(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
    assert resp.status_code == 200
    raw = resp.json()["raw_resume_text"]
    assert "Backend Engineer at Acme (2021-2024)" in raw
    assert "Built Python APIs with PostgreSQL" in raw
    assert "Reduced latency by 40% | Docker" in raw


async def test_upload_pdf_extracts_text(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_llm(monkeypatch, evidence=_evidence(["Python", "PostgreSQL"]))
    async with _client() as client:
        resp = await client.post(
            "/api/v2/profile/upload",
            files={
                "file": (
                    "resume.pdf",
                    _make_pdf_bytes("Python and PostgreSQL"),
                    "application/pdf",
                )
            },
        )
    assert resp.status_code == 200
    assert resp.json()["raw_resume_text"] == "Python and PostgreSQL"


async def test_upload_empty_or_unsupported_file_rejected() -> None:
    async with _client() as client:
        empty = await client.post(
            "/api/v2/profile/upload",
            files={"file": ("resume.txt", b"", "text/plain")},
        )
        unsupported = await client.post(
            "/api/v2/profile/upload",
            files={"file": ("resume.exe", b"data", "application/octet-stream")},
        )
    assert empty.status_code == 422
    assert unsupported.status_code == 422
    assert "Unsupported resume file type" in unsupported.json()["detail"]


async def test_analyze_fit_uses_profile_and_job_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_llm(monkeypatch, jd=_jd(["Python", "Kubernetes"]))
    scraped: list[str] = []

    async def fake_scrape(url: str) -> dict[str, str]:
        scraped.append(url)
        return {
            "title": "Backend Engineer",
            "company": "Acme",
            "description": "Backend Engineer. Must have Python and Kubernetes.",
        }

    monkeypatch.setattr(job_scraper, "extract_job_from_url", fake_scrape)

    async with _client() as client:
        created = await client.post(
            "/api/v2/profile",
            json={
                "verified_skills": ["Python", "PostgreSQL"],
                "roles": ["Backend Engineer at Acme (2021-2024)"],
                "metrics": [],
                "projects": [],
            },
        )
        assert created.status_code == 200

        url_resp = await client.post(
            "/api/v2/analyze-fit",
            json={"job_url": "https://example.com/jobs/1"},
        )
        assert url_resp.status_code == 200
        data = url_resp.json()
        assert scraped == ["https://example.com/jobs/1"]
        assert data["parsed_jd"]["role_title"] == "Backend Engineer"
        assert data["candidate_evidence"]["verified_skills"] == ["Python", "PostgreSQL"]
        assert data["gap_analysis"]["matched_items"] == ["Python"]
        assert data["critical_gaps"] == ["Kubernetes"]

        text_resp = await client.post(
            "/api/v2/analyze-fit",
            json={"job_description": "Backend Engineer. Must have Python and Kubernetes."},
        )
        assert text_resp.status_code == 200

    assert calls["ParsedJD"] == 2
    assert calls["CandidateEvidence"] == 0


async def test_analyze_fit_requires_job_source_and_candidate_profile() -> None:
    async with _client() as client:
        no_job = await client.post("/api/v2/analyze-fit", json={"resume_text": "RESUME"})
        assert no_job.status_code == 422
        no_profile = await client.post(
            "/api/v2/analyze-fit", json={"job_description": "JD text"}
        )
    assert no_profile.status_code == 422
    assert "Master Candidate Profile" in no_profile.json()["detail"]


async def test_job_url_scrape_failure_returns_422(monkeypatch: pytest.MonkeyPatch) -> None:
    async def failing_scrape(url: str) -> dict[str, str]:
        raise RuntimeError("scraper timeout")

    monkeypatch.setattr(job_scraper, "extract_job_from_url", failing_scrape)
    async with _client() as client:
        resp = await client.post(
            "/api/v2/analyze-fit",
            json={"job_url": "https://example.com/jobs/1", "resume_text": "RESUME"},
        )
    assert resp.status_code == 422
    assert "Could not scrape job URL" in resp.json()["detail"]


async def test_tailor_with_profile_and_job_url_merges_confirmation_into_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_llm(
        monkeypatch,
        jd=_jd(["Python", "Kubernetes"]),
        tailor=[_tailored()],
        critic=[_passed()],
    )

    async def fake_scrape(url: str) -> dict[str, str]:
        return {
            "title": "Backend Engineer",
            "company": "Acme",
            "description": "Backend Engineer. Must have Python and Kubernetes.",
        }

    monkeypatch.setattr(job_scraper, "extract_job_from_url", fake_scrape)

    async with _client() as client:
        created = await client.post(
            "/api/v2/profile",
            json={
                "verified_skills": ["Python"],
                "roles": ["Backend Engineer at Acme (2021-2024)"],
                "metrics": [],
                "projects": [],
            },
        )
        assert created.status_code == 200

        start = await client.post(
            "/api/v2/tailor/start",
            json={"job_url": "https://example.com/jobs/1"},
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
                    "notes": ["Managed Kubernetes clusters at Acme"],
                },
            },
        )
        assert resumed.status_code == 200
        assert resumed.json()["status"] == "completed"

        profile = (await client.get("/api/v2/profile")).json()
        assert profile["evidence"]["verified_skills"] == ["Python", "Kubernetes"]
        assert (
            "Candidate confirmation: Managed Kubernetes clusters at Acme"
            in profile["evidence"]["projects"]
        )
        assert profile["raw_resume_text"] == ""

    assert calls["ParsedJD"] == 1
    assert calls["CandidateEvidence"] == 0
    assert calls["TailoredResumeOutput"] == 1
    assert calls["CriticVerdict"] == 1


async def test_tailor_resume_save_to_profile_false_skips_profile_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_llm(
        monkeypatch,
        jd=_jd(["Python", "Docker"]),
        tailor=[_tailored()],
        critic=[_passed()],
    )
    async with _client() as client:
        await client.post(
            "/api/v2/profile",
            json={
                "verified_skills": ["Python"],
                "roles": ["Backend Engineer at Acme"],
                "metrics": [],
                "projects": [],
            },
        )
        start = await client.post(
            "/api/v2/tailor/start",
            json={"job_description": "Need Python and Docker."},
        )
        assert start.status_code == 200
        started = start.json()
        assert started["critical_gaps"] == ["Docker"]

        resumed = await client.post(
            "/api/v2/tailor/resume",
            json={
                "thread_id": started["thread_id"],
                "clarification": {
                    "confirmed_skills": ["Docker"],
                    "notes": ["Used Docker in production"],
                },
                "save_to_profile": False,
            },
        )
        assert resumed.status_code == 200
        profile = (await client.get("/api/v2/profile")).json()
        assert profile["evidence"]["verified_skills"] == ["Python"]
        assert profile["evidence"]["projects"] == []
