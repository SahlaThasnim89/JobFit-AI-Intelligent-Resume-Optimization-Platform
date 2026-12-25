"""Request schemas for the /api/v2 agent endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class _RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class TailorStartRequest(_RequestModel):
    job_description: str = Field(min_length=1, description="Full job description text.")
    resume_text: str = Field(min_length=1, description="Candidate resume text.")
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


class AnalyzeFitRequest(_RequestModel):
    job_description: str = Field(min_length=1, description="Full job description text.")
    resume_text: str = Field(min_length=1, description="Candidate resume text.")
