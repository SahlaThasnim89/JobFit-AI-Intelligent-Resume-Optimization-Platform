"""SQLAlchemy model for the persistent Master Candidate Profile."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import JSON, Column, DateTime, String, Text

from models.job_model import Base


def _utcnow() -> datetime:
    return datetime.now(UTC)


class CandidateProfile(Base):
    """One row per candidate profile; ``profile_id`` defaults to ``"default"``."""

    __tablename__ = "candidate_profiles"

    profile_id = Column(String, primary_key=True, default="default")
    raw_resume_text = Column(Text, nullable=False, default="")
    evidence_json = Column(JSON, nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
    )
