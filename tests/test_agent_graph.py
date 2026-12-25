"""Tests for the stateful resume agent graph (no network / real LLM calls)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pytest

import services.agent_graph as ag
from schemas.agent_schemas import (
    CandidateEvidence,
    CriticVerdict,
    ParsedJD,
    TailoredResumeOutput,
)

JD_TEXT = "We need a backend engineer with Python and Kubernetes. Remote friendly."
RESUME_TEXT = "Backend engineer with 4 years of Python experience at Acme."


def _fake_llm(
    monkeypatch: pytest.MonkeyPatch,
    *,
    jd: ParsedJD,
    evidence: CandidateEvidence,
    tailor: list[TailoredResumeOutput],
    critic: list[CriticVerdict],
) -> tuple[Counter[str], dict[str, list[str]]]:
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
    return calls, prompts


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


def _tailored(bullets: list[str] | None = None) -> TailoredResumeOutput:
    return TailoredResumeOutput(
        summary="Backend engineer focused on reliable Python services.",
        tailored_bullets=bullets or ["Built Python services at Acme."],
        ats_keywords_added=["Python"],
    )


def _passed() -> CriticVerdict:
    return CriticVerdict(passed=True, fabricated_claims=[], feedback="All claims grounded.")


async def test_happy_path_completes_without_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, _ = _fake_llm(
        monkeypatch,
        jd=_jd(["Python"], ["Docker"]),
        evidence=_evidence(["Python", "Docker"]),
        tailor=[_tailored()],
        critic=[_passed()],
    )

    result = await ag.run_resume_agent(JD_TEXT, RESUME_TEXT)

    assert result["status"] == "completed"
    assert result["awaiting_clarification"] is False
    assert result["critical_gaps"] == []
    assert result["gap_analysis"]["match_score"] == 100
    assert result["critic_verdict"]["passed"] is True
    assert result["retry_count"] == 0
    assert result["tailored_resume"]["summary"]
    assert calls["ParsedJD"] == 1
    assert calls["CandidateEvidence"] == 1
    assert calls["TailoredResumeOutput"] == 1
    assert calls["CriticVerdict"] == 1


async def test_critical_gap_interrupts_and_resume_merges_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, _ = _fake_llm(
        monkeypatch,
        jd=_jd(["Python", "Kubernetes"]),
        evidence=_evidence(["Python"]),
        tailor=[_tailored(["Built Python services."])],
        critic=[_passed()],
    )

    first = await ag.run_resume_agent(JD_TEXT, RESUME_TEXT)

    assert first["awaiting_clarification"] is True
    assert first["status"] == "awaiting_clarification"
    assert first["critical_gaps"] == ["Kubernetes"]
    assert first["clarification"]["type"] == "clarification_required"
    assert len(first["clarification"]["questions"]) == 1
    assert calls["TailoredResumeOutput"] == 0
    assert calls["CriticVerdict"] == 0

    resumed = await ag.resume_agent_with_clarification(
        first["thread_id"],
        {
            "confirmed_skills": ["Kubernetes"],
            "notes": ["Operated Kubernetes clusters at Acme"],
        },
    )

    assert resumed["status"] == "completed"
    assert resumed["clarified"] is True
    assert resumed["critical_gaps"] == []
    assert resumed["gap_analysis"]["match_score"] == 100
    assert "Kubernetes" in resumed["candidate_evidence"]["verified_skills"]
    assert any(
        "Operated Kubernetes clusters at Acme" in item
        for item in resumed["candidate_evidence"]["projects"]
    )
    # parse_inputs must NOT re-run on resume; evidence was merged deterministically.
    assert calls["ParsedJD"] == 1
    assert calls["CandidateEvidence"] == 1
    assert calls["TailoredResumeOutput"] == 1
    assert calls["CriticVerdict"] == 1


async def test_skip_clarification_continues_with_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, _ = _fake_llm(
        monkeypatch,
        jd=_jd(["Kubernetes"]),
        evidence=_evidence([]),
        tailor=[_tailored()],
        critic=[_passed()],
    )

    first = await ag.run_resume_agent(JD_TEXT, RESUME_TEXT)
    assert first["awaiting_clarification"] is True

    resumed = await ag.resume_agent_with_clarification(first["thread_id"], "skip")

    assert resumed["status"] == "completed"
    assert resumed["clarified"] is True
    assert resumed["critical_gaps"] == ["Kubernetes"]
    assert resumed["candidate_evidence"]["verified_skills"] == []
    assert calls["TailoredResumeOutput"] == 1
    assert calls["CriticVerdict"] == 1


async def test_critic_retry_then_pass_feeds_back_feedback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, prompts = _fake_llm(
        monkeypatch,
        jd=_jd(["Python"]),
        evidence=_evidence(["Python"]),
        tailor=[_tailored(["Built Python services with AWS."]), _tailored()],
        critic=[
            CriticVerdict(
                passed=False,
                fabricated_claims=["Built Python services with AWS."],
                feedback="Remove the unverified AWS claim.",
            ),
            _passed(),
        ],
    )

    result = await ag.run_resume_agent(JD_TEXT, RESUME_TEXT)

    assert result["status"] == "completed"
    assert result["retry_count"] == 1
    assert result["critic_verdict"]["passed"] is True
    assert calls["TailoredResumeOutput"] == 2
    assert calls["CriticVerdict"] == 2
    second_tailor_prompt = prompts["TailoredResumeOutput"][1]
    assert "Remove the unverified AWS claim." in second_tailor_prompt
    assert "CRITIC FEEDBACK" in second_tailor_prompt


async def test_critic_retries_are_bounded_to_two(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, _ = _fake_llm(
        monkeypatch,
        jd=_jd(["Python"]),
        evidence=_evidence(["Python"]),
        tailor=[_tailored()],
        critic=[
            CriticVerdict(
                passed=False,
                fabricated_claims=["Invented metric"],
                feedback="Remove the invented metric.",
            )
        ],
    )

    result = await ag.run_resume_agent(JD_TEXT, RESUME_TEXT)

    assert result["status"] == "max_retries_exceeded"
    assert result["retry_count"] == ag.MAX_CRITIC_RETRIES == 2
    assert result["critic_verdict"]["passed"] is False
    assert calls["TailoredResumeOutput"] == 3  # 1 initial attempt + 2 retries
    assert calls["CriticVerdict"] == 3


def test_score_gaps_uses_synonyms_and_semantics() -> None:
    jd = _jd(
        ["Python", "PostgreSQL", "Kubernetes"],
        ["AWS"],
    )
    evidence = CandidateEvidence(
        verified_skills=["Python", "Postgres"],
        roles=["Deployed services with k8s"],
        metrics=[],
        projects=[],
    )

    keyword, semantic, gap, critical = ag._score_gaps(jd, evidence)

    assert gap.matched_items == ["Python", "PostgreSQL", "Kubernetes"]
    assert gap.missing_items == ["AWS"]
    assert critical == []
    assert keyword > 0
    assert semantic > 0
    assert 80 <= gap.match_score <= 100


def test_score_gaps_flags_unrelated_skill_as_real_gap() -> None:
    jd = _jd(["Django"])
    evidence = _evidence(["Python"])

    _, _, gap, critical = ag._score_gaps(jd, evidence)

    assert gap.matched_items == []
    assert gap.missing_items == ["Django"]
    assert critical == ["Django"]
    assert len(gap.clarifying_questions) == 1
    assert gap.match_score < 50


async def test_provider_fallback_order_and_fallback_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    for key in (
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_MODEL",
        "GROQ_BASE_URL",
        "GROQ_MODEL",
        "LLM_FALLBACK_API_KEY",
        "LLM_FALLBACK_BASE_URL",
        "LLM_FALLBACK_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)

    providers = ag.get_llm_providers()
    assert [p.name for p in providers] == ["deepseek", "groq"]
    assert providers[0].base_url == "https://api.deepseek.com"
    assert providers[0].model == "deepseek-chat"

    attempts: list[str] = []

    async def fake_provider(
        provider: ag.LLMProvider,
        schema: type[Any],
        *,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
    ) -> Any:
        attempts.append(provider.name)
        if provider.name == "deepseek":
            raise RuntimeError("primary is down")
        return _jd(["Python"])

    monkeypatch.setattr(ag, "_call_provider_structured", fake_provider)

    result = await ag.call_structured(ParsedJD, system="s", user="u")

    assert result.role_title == "Backend Engineer"
    assert attempts == ["deepseek", "groq"]


async def test_no_llm_provider_raises_agent_llm_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in ("DEEPSEEK_API_KEY", "GROQ_API_KEY", "LLM_FALLBACK_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(ag.AgentLLMError):
        await ag.call_structured(ParsedJD, system="s", user="u")


def test_trace_span_is_noop_without_langfuse_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)

    with ag.trace_span("unit-test-span", metadata={"x": 1}) as span:
        assert span is None


def test_extract_json_object_handles_fences_and_prose() -> None:
    assert ag._extract_json_object('```json\n{"role_title": "X"}\n```') == {"role_title": "X"}
    assert ag._extract_json_object('Here: {"a": {"b": 2}} done') == {"a": {"b": 2}}


# --------------------------------------------------------------------------- #
# Golden-set tests (mocked LLM fixtures in tests/golden/*.json)
# --------------------------------------------------------------------------- #

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


def _load_golden(name: str) -> dict[str, Any]:
    return json.loads((GOLDEN_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _golden_llm(
    monkeypatch: pytest.MonkeyPatch, case: dict[str, Any]
) -> tuple[Counter[str], dict[str, list[str]]]:
    llm = case["llm"]
    return _fake_llm(
        monkeypatch,
        jd=ParsedJD.model_validate(llm["parsed_jd"]),
        evidence=CandidateEvidence.model_validate(llm["candidate_evidence"]),
        tailor=[TailoredResumeOutput.model_validate(item) for item in llm["tailor_responses"]],
        critic=[CriticVerdict.model_validate(item) for item in llm["critic_responses"]],
    )


async def test_golden_clean_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    case = _load_golden("clean_pass")
    calls, _ = _golden_llm(monkeypatch, case)
    expected = case["expected"]

    result = await ag.run_resume_agent(case["job_description"], case["resume_text"])

    assert result["status"] == expected["status"]
    assert result["awaiting_clarification"] == expected["awaiting_clarification"]
    assert result["gap_analysis"]["match_score"] == expected["match_score"]
    assert result["retry_count"] == expected["retry_count"]
    assert result["critic_verdict"]["passed"] == expected["critic_passed"]
    assert result["tailored_resume"]["summary"] == expected["tailored_summary"]
    assert result["tailored_resume"]["tailored_bullets"] == expected["tailored_bullets"]
    assert result["tailored_resume"]["ats_keywords_added"] == expected["ats_keywords_added"]
    assert calls["TailoredResumeOutput"] == 1
    assert calls["CriticVerdict"] == 1


async def test_golden_critic_catches_hallucinated_skill_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _load_golden("hallucination_retry")
    calls, prompts = _golden_llm(monkeypatch, case)
    expected = case["expected"]

    result = await ag.run_resume_agent(case["job_description"], case["resume_text"])

    assert result["status"] == expected["status"]
    assert result["awaiting_clarification"] == expected["awaiting_clarification"]
    assert result["retry_count"] == expected["retry_count"]
    assert result["critic_verdict"]["passed"] == expected["critic_passed"]
    assert result["tailored_resume"]["summary"] == expected["tailored_summary"]
    assert result["tailored_resume"]["tailored_bullets"] == expected["tailored_bullets"]
    assert result["tailored_resume"]["ats_keywords_added"] == expected["ats_keywords_added"]
    assert calls["TailoredResumeOutput"] == expected["tailor_calls"]
    assert calls["CriticVerdict"] == expected["critic_calls"]
    # The retry prompt must carry the critic's fabricated-claim feedback.
    assert expected["feedback_substring"] in prompts["TailoredResumeOutput"][1]


async def test_golden_hitl_interrupt_pause_and_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _load_golden("hitl_interrupt_resume")
    calls, _ = _golden_llm(monkeypatch, case)
    clarification = case["clarification"]
    expected = case["expected"]

    paused = await ag.run_resume_agent(case["job_description"], case["resume_text"])

    assert paused["awaiting_clarification"] is True
    assert paused["status"] == "awaiting_clarification"
    assert paused["critical_gaps"] == clarification["expected_critical_gaps"]
    assert len(paused["clarification"]["questions"]) == clarification["expected_question_count"]
    assert calls["TailoredResumeOutput"] == 0
    assert calls["CriticVerdict"] == 0

    resumed = await ag.resume_agent_with_clarification(
        paused["thread_id"], clarification["response"]
    )

    assert resumed["status"] == expected["status"]
    assert resumed["awaiting_clarification"] == expected["awaiting_clarification"]
    assert resumed["clarified"] == expected["clarified"]
    assert resumed["critical_gaps"] == []
    assert resumed["gap_analysis"]["match_score"] >= expected["min_match_score"]
    assert resumed["retry_count"] == expected["retry_count"]
    assert resumed["critic_verdict"]["passed"] == expected["critic_passed"]
    assert resumed["candidate_evidence"]["verified_skills"] == expected["verified_skills"]
    assert expected["project_note"] in resumed["candidate_evidence"]["projects"]
    assert resumed["tailored_resume"]["summary"] == expected["tailored_summary"]
    assert resumed["tailored_resume"]["tailored_bullets"] == expected["tailored_bullets"]
    # Resuming from interrupt must not re-run parse_inputs.
    assert calls["ParsedJD"] == 1
    assert calls["CandidateEvidence"] == 1
    assert calls["TailoredResumeOutput"] == 1
    assert calls["CriticVerdict"] == 1
