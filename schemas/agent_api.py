"""Request schemas for the /api/v2 agent endpoints."""

from __future__ import annotations

from typing import Any, Self

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator


class _RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class _JobTargetRequest(_RequestModel):
    job_description: str | None = Field(
        default=None,
        min_length=1,
        description="Full job description text. Provide this or job_url.",
    )
    job_url: str | None = Field(
        default=None,
        min_length=1,
        description="Job posting URL scraped with Playwright. Provide this or job_description.",
    )
    resume_text: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Candidate resume text. When omitted, the stored Master Candidate Profile is used."
        ),
    )

    @model_validator(mode="after")
    def _require_job_source(self) -> Self:
        if bool(self.job_description) == bool(self.job_url):
            raise ValueError("Provide exactly one of job_description or job_url")
        return self


class TailorStartRequest(_JobTargetRequest):
    thread_id: str | None = Field(
        default=None,
        min_length=1,
        description="Optional LangGraph thread id; generated when omitted.",
    )


class TailorResumeRequest(_RequestModel):
    thread_id: str = Field(min_length=1, description="Thread id returned by /tailor/start.")
    clarification: Any = Field(
        validation_alias=AliasChoices("clarification", "answers"),
        description=(
            "User answers: free text, a list of confirmed skills, or an object like "
            "{'confirmed_skills': [...], 'answers': {skill: answer}, 'notes': [...]}."
        ),
    )
    save_to_profile: bool = Field(
        default=True,
        description=(
            "When true, confirmed HITL skills/notes are merged back into the stored "
            "Master Candidate Profile."
        ),
    )


class AnalyzeFitRequest(_JobTargetRequest):
    pass


class ProfilePostRequest(_RequestModel):
    resume_text: str | None = Field(
        default=None,
        min_length=1,
        description="Resume text to parse into CandidateEvidence and store as raw_resume_text.",
    )
    verified_skills: list[str] | None = Field(
        default=None, description="Manual verified skills to merge into the profile."
    )
    roles: list[str] | None = Field(default=None, description="Manual roles to merge.")
    metrics: list[str] | None = Field(default=None, description="Manual metrics to merge.")
    projects: list[str] | None = Field(default=None, description="Manual projects to merge.")

    @model_validator(mode="after")
    def _require_profile_input(self) -> Self:
        manual_fields = (self.verified_skills, self.roles, self.metrics, self.projects)
        if self.resume_text is None and all(value is None for value in manual_fields):
            raise ValueError(
                "Provide resume_text and/or at least one of "
                "verified_skills, roles, metrics, projects"
            )
        return self
