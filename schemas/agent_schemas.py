"""Strict Pydantic schemas for the agentic resume optimization pipeline.

These models are the contract between the LLM agents (JD parser, evidence
extractor, gap analyzer, resume tailor, critic) and the deterministic parts of
the system. Every model:

* forbids unknown fields (``extra="forbid"``) so extra keys from a model
  response fail loudly instead of being silently dropped;
* runs in strict mode (no implicit type coercion, e.g. ``"85"`` is not an int);
* strips and de-duplicates string lists, rejecting blank entries.
"""

from __future__ import annotations

from typing import Annotated, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


def _clean_str_list(values: list[str]) -> list[str]:
    """Reject blank items and de-duplicate (case-insensitive), preserving order."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        item = item.strip()
        if not item:
            raise ValueError("List items must be non-empty strings")
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(item)
    return cleaned


CleanStrList = Annotated[list[str], AfterValidator(_clean_str_list)]
NonEmptyCleanStrList = Annotated[
    list[str],
    Field(min_length=1),
    AfterValidator(_clean_str_list),
]


class AgentSchema(BaseModel):
    """Shared strict configuration for all agent input/output models."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )


class ParsedJD(AgentSchema):
    """Structured representation of a job description."""

    role_title: str = Field(
        min_length=1,
        description="Hiring role title, e.g. 'Senior Backend Engineer'.",
    )
    must_have_skills: CleanStrList = Field(
        description="Non-negotiable skills/technologies required by the role.",
    )
    nice_to_have_skills: CleanStrList = Field(
        description="Preferred skills that are not strictly required.",
    )
    experience_years: str | None = Field(
        description="Required experience, e.g. '3+ years'. Null if not specified.",
    )
    location_constraints: CleanStrList = Field(
        description="Location/remote constraints, e.g. ['Remote', 'EU timezone'].",
    )


class CandidateEvidence(AgentSchema):
    """Facts verified from the candidate's source resume (grounding data)."""

    verified_skills: CleanStrList = Field(
        description="Skills explicitly evidenced in the resume.",
    )
    roles: CleanStrList = Field(
        description="Work history entries, e.g. 'Backend Engineer @ Acme (2021-2024)'.",
    )
    metrics: CleanStrList = Field(
        description="Quantified achievements found in the resume, e.g. 'Cut p95 latency by 40%'.",
    )
    projects: CleanStrList = Field(
        description="Notable projects evidenced in the resume.",
    )


class GapAnalysis(AgentSchema):
    """Comparison of candidate evidence against the parsed job description."""

    match_score: int = Field(
        ge=0,
        le=100,
        description="Overall match score from 0 (no fit) to 100 (perfect fit).",
    )
    matched_items: CleanStrList = Field(
        description="Candidate evidence that satisfies JD requirements.",
    )
    missing_items: CleanStrList = Field(
        description="JD requirements with no supporting candidate evidence.",
    )
    clarifying_questions: CleanStrList = Field(
        description="Questions to ask the candidate to close evidence gaps.",
    )


class TailoredResumeOutput(AgentSchema):
    """Resume content rewritten to target the JD using only verified evidence."""

    summary: str = Field(
        min_length=1,
        description="Tailored professional summary written from verified evidence.",
    )
    tailored_bullets: NonEmptyCleanStrList = Field(
        description="Tailored resume bullet points grounded in candidate evidence.",
    )
    ats_keywords_added: CleanStrList = Field(
        description="ATS keywords incorporated from the JD using only verified evidence.",
    )


class CriticVerdict(AgentSchema):
    """Reviewer verdict on a tailored resume output."""

    passed: bool = Field(
        description="True only if every claim is grounded in candidate evidence.",
    )
    fabricated_claims: CleanStrList = Field(
        description="Claims unsupported by candidate evidence (must be empty when passed).",
    )
    feedback: str = Field(
        description="Actionable critique for the resume-tailoring agent.",
    )

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.passed and self.fabricated_claims:
            raise ValueError("passed=True is inconsistent with non-empty fabricated_claims")
        if not self.passed and not self.feedback.strip():
            raise ValueError("feedback is required when passed=False")
        return self


__all__ = [
    "AgentSchema",
    "CandidateEvidence",
    "CriticVerdict",
    "GapAnalysis",
    "ParsedJD",
    "TailoredResumeOutput",
]
