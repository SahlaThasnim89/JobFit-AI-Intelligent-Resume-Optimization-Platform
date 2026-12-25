"""API v2 routes exposing the stateful resume optimization agent."""

from __future__ import annotations

import logging
from typing import Annotated, Any, NoReturn

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from schemas.agent_api import (
    AnalyzeFitRequest,
    ProfilePostRequest,
    TailorResumeRequest,
    TailorStartRequest,
)
from schemas.agent_schemas import CandidateEvidence
from services import agent_graph as agent_service
from services import profile_service
from services.agent_graph import AgentLLMError
from services.job_input import resolve_job_description
from utils.resume_extractor import extract_resume_text_async

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2", tags=["agent"])


def _raise_http(exc: Exception, action: str) -> NoReturn:
    if isinstance(exc, AgentLLMError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"LLM service unavailable: {exc}",
        ) from exc
    if isinstance(exc, ValueError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    logger.exception("Agent request '%s' failed", action)
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"{action} failed",
    ) from exc


@router.post("/profile/upload")
async def upload_profile(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    """Upload a .pdf, .docx, or .txt resume to create/update the Master Candidate Profile."""
    try:
        content = await file.read()
        text = await extract_resume_text_async(file.filename, content)
        evidence = await agent_service.extract_candidate_evidence(text)
        return await profile_service.upsert_profile(
            resume_text=text,
            parsed_evidence=evidence,
        )
    except Exception as exc:
        _raise_http(exc, "profile/upload")


@router.post("/profile")
async def save_profile(payload: ProfilePostRequest) -> dict[str, Any]:
    """Create/update the Master Candidate Profile from resume text and/or manual fields."""
    try:
        parsed_evidence = None
        if payload.resume_text:
            parsed_evidence = await agent_service.extract_candidate_evidence(
                payload.resume_text
            )
        manual = {
            "verified_skills": payload.verified_skills,
            "roles": payload.roles,
            "metrics": payload.metrics,
            "projects": payload.projects,
        }
        return await profile_service.upsert_profile(
            resume_text=payload.resume_text,
            parsed_evidence=parsed_evidence,
            manual=manual,
        )
    except Exception as exc:
        _raise_http(exc, "profile/save")


@router.get("/profile")
async def get_profile() -> dict[str, Any]:
    """Return the stored Master Candidate Profile (404 when not created yet)."""
    try:
        profile = await profile_service.get_profile()
        if profile is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Candidate profile has not been created yet",
            )
        return profile
    except HTTPException:
        raise
    except Exception as exc:
        _raise_http(exc, "profile/get")


@router.post("/tailor/start")
async def tailor_start(payload: TailorStartRequest) -> dict[str, Any]:
    """Run tailoring up to the HITL clarification interrupt or completion."""
    try:
        job_description = await resolve_job_description(
            payload.job_description, payload.job_url
        )
        resume_text, evidence = await profile_service.resolve_candidate_input(
            payload.resume_text
        )
        return await agent_service.run_resume_agent(
            job_description,
            resume_text,
            candidate_evidence=evidence,
            thread_id=payload.thread_id,
        )
    except Exception as exc:
        _raise_http(exc, "tailor/start")


@router.post("/tailor/resume")
async def tailor_resume(payload: TailorResumeRequest) -> dict[str, Any]:
    """Resume an interrupted thread with the user's clarification answers."""
    try:
        snapshot = await agent_service.get_thread_snapshot(payload.thread_id)
        if not snapshot["exists"]:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No session found for thread_id '{payload.thread_id}'",
            )
        if not snapshot["awaiting_clarification"]:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Thread '{payload.thread_id}' is not awaiting clarification",
            )
        result = await agent_service.resume_agent_with_clarification(
            payload.thread_id, payload.clarification
        )
        if payload.save_to_profile and result.get("candidate_evidence"):
            await profile_service.merge_evidence_into_profile(
                CandidateEvidence.model_validate(result["candidate_evidence"])
            )
        return result
    except HTTPException:
        raise
    except Exception as exc:
        _raise_http(exc, "tailor/resume")


@router.post("/analyze-fit")
async def analyze_fit(payload: AnalyzeFitRequest) -> dict[str, Any]:
    """Analyze resume/JD fit with deterministic scoring (no resume generation)."""
    try:
        job_description = await resolve_job_description(
            payload.job_description, payload.job_url
        )
        resume_text, evidence = await profile_service.resolve_candidate_input(
            payload.resume_text
        )
        return await agent_service.analyze_job_fit(
            job_description,
            resume_text,
            candidate_evidence=evidence,
        )
    except Exception as exc:
        _raise_http(exc, "analyze-fit")
