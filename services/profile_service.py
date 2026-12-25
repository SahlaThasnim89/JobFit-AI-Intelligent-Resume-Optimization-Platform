"""Persistence helpers for the Master Candidate Profile stored in SQLite."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from db.session import AsyncSessionLocal
from models.candidate_profile_model import CandidateProfile
from schemas.agent_schemas import CandidateEvidence

logger = logging.getLogger(__name__)

DEFAULT_PROFILE_ID = "default"
_EVIDENCE_FIELDS = ("verified_skills", "roles", "metrics", "projects")

_profile_schema_ready = False


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _empty_evidence() -> CandidateEvidence:
    return CandidateEvidence(verified_skills=[], roles=[], metrics=[], projects=[])


async def _ensure_profile_schema() -> None:
    """Create the candidate_profiles table on first use (e.g. in the MCP process)."""
    global _profile_schema_ready
    if _profile_schema_ready:
        return
    bind = getattr(AsyncSessionLocal, "kw", {}).get("bind")
    if bind is None:
        return
    async with bind.begin() as conn:
        await conn.run_sync(CandidateProfile.__table__.create, checkfirst=True)
    _profile_schema_ready = True


def _evidence_from_row(row: CandidateProfile) -> CandidateEvidence:
    return CandidateEvidence.model_validate(row.evidence_json or _empty_evidence().model_dump())


def _serialize(row: CandidateProfile) -> dict[str, Any]:
    evidence = _evidence_from_row(row).model_dump()
    updated_at = row.updated_at
    if isinstance(updated_at, datetime):
        if updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=UTC)
        updated_at_value = updated_at.isoformat()
    else:
        updated_at_value = str(updated_at) if updated_at is not None else None
    return {
        "profile_id": row.profile_id,
        "raw_resume_text": row.raw_resume_text or "",
        "evidence": evidence,
        "evidence_json": evidence,
        "updated_at": updated_at_value,
    }


def _merge_evidence(
    base: CandidateEvidence,
    manual: dict[str, list[str] | None] | None = None,
    incoming: CandidateEvidence | None = None,
) -> CandidateEvidence:
    """Union evidence fields; CandidateEvidence re-validates/dedupes the lists."""
    merged: dict[str, list[str]] = {
        field: list(getattr(base, field)) for field in _EVIDENCE_FIELDS
    }
    if manual:
        for field in _EVIDENCE_FIELDS:
            values = manual.get(field)
            if values is not None:
                merged[field].extend(values)
    if incoming is not None:
        for field in _EVIDENCE_FIELDS:
            merged[field].extend(getattr(incoming, field))
    return CandidateEvidence(**merged)


async def get_profile(profile_id: str = DEFAULT_PROFILE_ID) -> dict[str, Any] | None:
    """Return the stored profile as a JSON-ready dict, or ``None`` if absent."""
    await _ensure_profile_schema()
    async with AsyncSessionLocal() as session:
        row = await session.get(CandidateProfile, profile_id)
        if row is None:
            return None
        return _serialize(row)


async def upsert_profile(
    *,
    profile_id: str = DEFAULT_PROFILE_ID,
    resume_text: str | None = None,
    parsed_evidence: CandidateEvidence | None = None,
    manual: dict[str, list[str] | None] | None = None,
) -> dict[str, Any]:
    """Create or update the profile.

    * When ``parsed_evidence`` is supplied (upload / resume_text POST), evidence starts from
      the parsed resume evidence and manual fields are merged on top; the raw resume text is
      replaced.
    * When only manual fields are supplied, they are merged into the existing stored evidence
      (or an empty base for a brand-new manual profile) and the existing raw resume text is kept.
    """
    cleaned_resume = (resume_text or "").strip() or None
    manual = manual or {}
    has_manual = any(value is not None for value in manual.values())
    if parsed_evidence is None and cleaned_resume is None and not has_manual:
        raise ValueError(
            "resume_text or at least one manual evidence field is required"
        )

    await _ensure_profile_schema()
    async with AsyncSessionLocal() as session:
        row = await session.get(CandidateProfile, profile_id)
        if parsed_evidence is not None:
            base = parsed_evidence
            raw_resume_text = (
                cleaned_resume
                if cleaned_resume is not None
                else (row.raw_resume_text if row is not None else "")
            )
        else:
            base = _evidence_from_row(row) if row is not None else _empty_evidence()
            raw_resume_text = (
                cleaned_resume
                if cleaned_resume is not None
                else (row.raw_resume_text if row is not None else "")
            )

        evidence = _merge_evidence(base, manual=manual)
        if row is None:
            row = CandidateProfile(
                profile_id=profile_id,
                raw_resume_text=raw_resume_text,
                evidence_json=evidence.model_dump(),
                updated_at=_utcnow(),
            )
            session.add(row)
        else:
            row.raw_resume_text = raw_resume_text
            row.evidence_json = evidence.model_dump()
            row.updated_at = _utcnow()
        await session.commit()
        await session.refresh(row)
        return _serialize(row)


async def merge_evidence_into_profile(
    evidence: CandidateEvidence | dict[str, Any],
    profile_id: str = DEFAULT_PROFILE_ID,
) -> dict[str, Any] | None:
    """Union new evidence (e.g. HITL confirmations) into an existing stored profile."""
    incoming = (
        evidence
        if isinstance(evidence, CandidateEvidence)
        else CandidateEvidence.model_validate(evidence)
    )
    await _ensure_profile_schema()
    async with AsyncSessionLocal() as session:
        row = await session.get(CandidateProfile, profile_id)
        if row is None:
            return None
        merged = _merge_evidence(_evidence_from_row(row), incoming=incoming)
        row.evidence_json = merged.model_dump()
        row.updated_at = _utcnow()
        await session.commit()
        await session.refresh(row)
        return _serialize(row)


async def resolve_candidate_input(
    resume_text: str | None,
) -> tuple[str | None, CandidateEvidence | None]:
    """Return explicit resume text, or fall back to the stored Master Profile evidence."""
    text = (resume_text or "").strip()
    if text:
        return text, None
    profile = await get_profile()
    if profile is None:
        raise ValueError(
            "resume_text was not provided and no Master Candidate Profile exists; "
            "create one via POST /api/v2/profile/upload or POST /api/v2/profile first"
        )
    evidence = CandidateEvidence.model_validate(profile["evidence_json"])
    return (profile["raw_resume_text"] or None), evidence
