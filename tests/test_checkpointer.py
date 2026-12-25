"""Tests that HITL threads persist in the shared SQLite DB across restarts."""

from __future__ import annotations

from typing import Any

import pytest

import services.agent_graph as ag
from schemas.agent_schemas import (
    CandidateEvidence,
    CriticVerdict,
    ParsedJD,
    TailoredResumeOutput,
)


async def test_hitl_thread_survives_sqlite_restart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    db_path = tmp_path / "jobfit.db"
    monkeypatch.setenv("AGENT_CHECKPOINT_BACKEND", "sqlite")
    monkeypatch.setenv("AGENT_CHECKPOINT_DB_PATH", str(db_path))

    parsed_jd = ParsedJD(
        role_title="Backend Engineer",
        must_have_skills=["Python", "Kubernetes"],
        nice_to_have_skills=[],
        experience_years="3+ years",
        location_constraints=["Remote"],
    )
    evidence = CandidateEvidence(
        verified_skills=["Python"],
        roles=["Backend Engineer at Acme (2021-2024)"],
        metrics=["Reduced latency by 40%"],
        projects=[],
    )
    tailored = TailoredResumeOutput(
        summary="Backend Engineer with Python and Kubernetes experience at Acme.",
        tailored_bullets=["Built Python services at Acme."],
        ats_keywords_added=["Python", "Kubernetes"],
    )
    verdict = CriticVerdict(
        passed=True, fabricated_claims=[], feedback="All claims grounded."
    )

    async def fake_call_structured(
        schema: type[Any],
        *,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        span_name: str = "llm_call",
    ) -> Any:
        if schema is ParsedJD:
            return parsed_jd
        if schema is CandidateEvidence:
            return evidence
        if schema is TailoredResumeOutput:
            return tailored
        if schema is CriticVerdict:
            return verdict
        raise AssertionError(f"unexpected schema: {schema}")

    monkeypatch.setattr(ag, "call_structured", fake_call_structured)

    try:
        paused = await ag.run_resume_agent(
            "Backend Engineer. Must have Python and Kubernetes.",
            "Backend Engineer at Acme (2021-2024). Built Python services.",
            thread_id="persist-thread-1",
        )
        assert paused["awaiting_clarification"] is True
        assert db_path.exists()

        # Simulate a server restart: drop the in-process graph/connection, keep the DB file.
        await ag.close_agent_checkpointer()
        assert ag._sqlite_graph is None
        assert ag._sqlite_conn is None

        snapshot = await ag.get_thread_snapshot("persist-thread-1")
        assert snapshot["exists"] is True
        assert snapshot["awaiting_clarification"] is True
        assert snapshot["clarification"]["critical_gaps"] == ["Kubernetes"]

        resumed = await ag.resume_agent_with_clarification(
            "persist-thread-1",
            {
                "confirmed_skills": ["Kubernetes"],
                "notes": ["Used Kubernetes at Acme for 2 years"],
            },
        )
        assert resumed["status"] == "completed"
        assert resumed["clarified"] is True
        assert "Kubernetes" in resumed["candidate_evidence"]["verified_skills"]
        assert resumed["critic_verdict"]["passed"] is True
    finally:
        await ag.close_agent_checkpointer()
