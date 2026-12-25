"""API v2 routes exposing the stateful resume optimization agent."""

from __future__ import annotations

import logging
from typing import Any, NoReturn

from fastapi import APIRouter, HTTPException, status

from schemas.agent_api import AnalyzeFitRequest, TailorResumeRequest, TailorStartRequest
from services import agent_graph as agent_service
from services.agent_graph import AgentLLMError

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
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    logger.exception("Agent request '%s' failed", action)
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"{action} failed",
    ) from exc


@router.post("/tailor/start")
async def tailor_start(payload: TailorStartRequest) -> dict[str, Any]:
    """Run tailoring up to the HITL clarification interrupt or completion."""
    try:
        return await agent_service.run_resume_agent(
            payload.job_description,
            payload.resume_text,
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
        return await agent_service.resume_agent_with_clarification(
            payload.thread_id, payload.clarification
        )
    except HTTPException:
        raise
    except Exception as exc:
        _raise_http(exc, "tailor/resume")


@router.post("/analyze-fit")
async def analyze_fit(payload: AnalyzeFitRequest) -> dict[str, Any]:
    """Analyze resume/JD fit with deterministic scoring (no resume generation)."""
    try:
        return await agent_service.analyze_job_fit(payload.job_description, payload.resume_text)
    except Exception as exc:
        _raise_http(exc, "analyze-fit")
